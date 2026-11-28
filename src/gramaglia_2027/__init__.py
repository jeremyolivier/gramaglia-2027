from pathlib import Path

from gramaglia_2027.race import Race

__all__ = ["Race"]

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    race = Race.from_gpx(ROOT / "resources" / "Monaco Run Gramaglia 2027.gpx")
    race.to_excel("race_analysis.xlsx", speed_kmh=10, mode="gap")  # constant 10 km/h GAP
    print(f"{race.name}: {race.distance_km:.1f} km, D+ {race.elevation_gain:.0f} m")
    print("Excel written: race_analysis.xlsx")
