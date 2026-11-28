"""Race analysis from a GPX file."""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal, Self

import gpx
import numpy as np
import polars as pl
import xlsxwriter

type Mode = Literal["speed", "gap"]

# Strava GAP (Grade Adjusted Pace) speed factor by grade (%): GAP = actual speed × factor.
# Strava does not publish its model (heart-rate based since 2017); these values were
# reverse-engineered by Aaron Schroeder:
# https://github.com/aaron-schroeder/specialsauce/blob/master/specialsauce/sources/strava.py (MIT)
STRAVA_GAP_FACTORS = {
    -45: 2.096, -30: 1.495, -25: 1.273, -20: 1.081, -15: 0.941, -10: 0.876, -8: 0.876,
    -6: 0.891, -4: 0.918, -2: 0.96, 0: 1.0, 2: 1.055, 4: 1.135, 6: 1.228, 8: 1.337,
    10: 1.459, 15: 1.846, 20: 2.297, 25: 2.727, 30: 3.158, 45: 4.286,
}  # fmt: skip


def gap_factor(grade_pct: pl.Series) -> pl.Series:
    """Strava GAP factor for each grade (%), linearly interpolated, clamped to ±45 %."""
    return pl.Series(np.interp(grade_pct, list(STRAVA_GAP_FACTORS), list(STRAVA_GAP_FACTORS.values())))


@dataclass(frozen=True)
class Race:
    """A race: one row per GPX point (lat, lon, elevation, cumulative distance in m)."""

    name: str
    points: pl.DataFrame

    @classmethod
    def from_gpx(cls, path: str | Path) -> Self:
        track = gpx.read_gpx(Path(path))
        points = [p for trk in track.trk for seg in trk.trkseg for p in seg.trkpt]
        df = pl.DataFrame(
            {
                "lat": [p.lat for p in points],
                "lon": [p.lon for p in points],
                "elevation": [p.ele for p in points],
                "distance": [0.0] + [a.distance_to(b) for a, b in pairwise(points)],
            }
        ).with_columns(pl.col("lat", "lon", "elevation").cast(pl.Float64), pl.col("distance").cum_sum())
        if df["elevation"].null_count():
            raise ValueError(f"{path}: every GPX point needs an elevation")
        return cls(name=track.trk[0].name or Path(path).stem, points=df)

    @property
    def distance_km(self) -> float:
        return self.points.select(pl.col("distance").max() / 1000).item()

    @property
    def elevation_gain(self) -> float:
        return self.points.select(pl.col("elevation").diff().clip(lower_bound=0).sum()).item()

    @property
    def max_elevation(self) -> float:
        return self.points.select(pl.col("elevation").max()).item()

    @property
    def grade_adjusted_distance_km(self) -> float:
        """Distance weighted by the Strava GAP factors ("Grade Adjusted Distance" in Strava exports)."""
        return float((self._segment_lengths() * self._gap_factors()).sum()) / 1000

    def gap_from_speed(self, speed_kmh: float) -> float:
        """Average GAP giving the same total time as a constant `speed_kmh`."""
        return speed_kmh * self.grade_adjusted_distance_km / self.distance_km

    def speed_from_gap(self, gap_kmh: float) -> float:
        """Average speed giving the same total time as a constant `gap_kmh`."""
        return gap_kmh * self.distance_km / self.grade_adjusted_distance_km

    def scaled(self, fraction: float) -> Race:
        """Same profile scaled horizontally by `fraction` (0 < fraction <= 1): distances and elevations
        are multiplied by it.

        Grades are unchanged (dz/d is invariant), so the GAP factors are the same; distance, D+ and
        estimated time are multiplied by `fraction`.
        """
        if not 0 < fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")
        if fraction == 1:
            return self
        points = self.points.with_columns(pl.col("distance") * fraction, pl.col("elevation") * fraction)
        return Race(name=f"{self.name} ({fraction:.0%})", points=points)

    def with_time(self, speed_kmh: float, mode: Mode = "speed") -> pl.DataFrame:
        """Points with an extra cumulative `time` column (s).

        mode = "speed": speed_kmh is a constant average speed.
        mode = "gap":   speed_kmh is an average GAP; actual speed = GAP / Strava factor.
        """
        duration = self._segment_lengths() / (speed_kmh / 3.6)
        if mode == "gap":
            duration = duration * self._gap_factors()
        return self.points.with_columns(time=duration.cum_sum())

    def total_time(self, speed_kmh: float, mode: Mode = "speed") -> float:
        """Estimated time for the whole race, in seconds."""
        return self.with_time(speed_kmh, mode).select(pl.col("time").max()).item()

    def _segment_lengths(self) -> pl.Series:
        """Length (m) of the segment ending at each point (0 for the first point)."""
        return self.points["distance"].diff().fill_null(0)

    def _gap_factors(self) -> pl.Series:
        """Strava GAP factor of the segment ending at each point."""
        dz = self.points["elevation"].diff().fill_null(0)
        return gap_factor((100 * dz / self._segment_lengths()).fill_nan(0))

    def grade_by_distance(self, km: float = 1) -> pl.DataFrame:
        """Average grade (%) for each `km`-kilometre slice."""
        return _grades(self.points, "distance", km * 1000).select(
            (pl.col("slice") * km).round(2).alias("start_km"),
            "grade_pct",
        )

    def grade_by_time(self, speed_kmh: float, mode: Mode = "speed", minutes: float = 1) -> pl.DataFrame:
        """Start, end, average grade (%), speed and GAP (km/h) for each `minutes`-minute slice.

        mode = "gap": the GAP is constant, the speed varies with the grade of each slice.
        mode = "speed": the speed is constant, the GAP varies.
        """
        start_s = (pl.col("slice") * minutes * 60).cast(pl.Int64)
        # end = start of the next slice (last slice: total time), so slices tile the race without overlap
        end_s = pl.min_horizontal((pl.col("slice") + 1) * minutes * 60, pl.lit(self.total_time(speed_kmh, mode)))
        end_s = end_s.round(0).cast(pl.Int64)
        d = self._segment_lengths()
        points = self.with_time(speed_kmh, mode).with_columns(
            dt=pl.col("time").diff(),
            weighted_d=d * self._gap_factors(),
        )
        return _grades(
            points,
            "time",
            minutes * 60,
            extra={
                "speed_kmh": (3.6 * pl.col("d").sum() / pl.col("dt").sum()).round(2),
                "gap_kmh": (3.6 * pl.col("weighted_d").sum() / pl.col("dt").sum()).round(2),
            },
        ).select(
            pl.format("{}:{}", start_s // 60, (start_s % 60).cast(pl.String).str.zfill(2)).alias("start"),
            pl.format("{}:{}", end_s // 60, (end_s % 60).cast(pl.String).str.zfill(2)).alias("end"),
            "grade_pct",
            "speed_kmh",
            "gap_kmh",
        )

    def to_excel(
        self, path: str | Path, speed_kmh: float, mode: Mode = "speed", km: float = 1, minutes: float = 1
    ) -> None:
        """Excel file with both grade tables, one sheet each."""
        with xlsxwriter.Workbook(Path(path)) as workbook:
            self.grade_by_distance(km).write_excel(workbook, worksheet="By distance")
            self.grade_by_time(speed_kmh, mode, minutes).write_excel(workbook, worksheet="By time")


def _grades(points: pl.DataFrame, column: str, size: float, extra: dict[str, pl.Expr] | None = None) -> pl.DataFrame:
    """Average grade (%) per slice of `size` along `column` (m or s), plus any `extra` aggregations.

    Each segment between two points goes into the slice where it starts.
    """
    return (
        points.with_columns(
            d=pl.col("distance").diff(),
            dz=pl.col("elevation").diff(),
            slice=(pl.col(column).shift(1) // size).cast(pl.Int64),
        )
        .drop_nulls("slice")
        .group_by("slice", maintain_order=True)
        .agg(grade_pct=(100 * pl.col("dz").sum() / pl.col("d").sum()).round(1), **(extra or {}))
    )
