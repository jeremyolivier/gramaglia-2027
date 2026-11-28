"""Race analysis app: summary, Finishers map, average grades by distance and by time.

Run from the project root:
    uv run streamlit run src/gramaglia_2027/app.py
"""

from pathlib import Path
from typing import Literal, cast

import altair as alt
import polars as pl
import streamlit as st
from pandas.io.formats.style import Styler

from gramaglia_2027.race import Race

# Repo root (works both locally and on Streamlit Cloud, where the cwd is not guaranteed)
ROOT = Path(__file__).resolve().parents[2]
GPX_FILE = ROOT / "resources" / "Monaco Run Gramaglia 2027.gpx"
# Interactive map Finishers embeds on its race page, built from the same GPX
FINISHERS_TRACE_URL = "https://www.finishers.com/fr/trace/c4607893-e719-4710-92d9-91fc3a40d8f7"
FINISHERS_RACE_URL = "https://www.finishers.com/course/monaco-run-gramaglia"
DEFAULT_GAP_KMH = 10.0  # 6:00 /km on the flat: a trained amateur
FR_AXIS = alt.Axis(labelExpr="replace(format(datum.value, '~g'), '.', ',')")  # 1,5 not 1.5, 2 not 2.0
FULL_COLOR_GRADE = 30  # grade (%) at which the colour is at full strength
CLIMB_RGB = (203, 24, 29)  # deep red at +FULL_COLOR_GRADE %
DESCENT_RGB = (8, 81, 156)  # deep blue at −FULL_COLOR_GRADE %
NEUTRAL_RGB = (140, 128, 96)  # sand at 0 %: dark enough to stay readable as text on white
TEXT_COLOR = "#31333f"  # light theme text; the theme is locked in .streamlit/config.toml


def grade_row_style(row) -> list[str]:
    """Style for every cell of a row: text colour in a continuous blue → sand → red gradient by grade (%)."""
    grade = max(-FULL_COLOR_GRADE, min(FULL_COLOR_GRADE, row["grade_pct"]))
    t = abs(grade) / FULL_COLOR_GRADE
    end = CLIMB_RGB if grade >= 0 else DESCENT_RGB
    rgb = tuple(round(a + (b - a) * t) for a, b in zip(NEUTRAL_RGB, end))
    return [f"color: rgb{rgb}"] * len(row)


def grade_histogram(grades: pl.DataFrame, km: float, total_km: float) -> None:
    """Bar chart of the average grade per distance slice, coloured like the time table."""
    data = (
        grades.with_columns(end_km=(pl.col("start_km") + km).clip(upper_bound=total_km))
        .with_columns(mid_km=(pl.col("start_km") + pl.col("end_km")) / 2)
        .with_columns(  # French-formatted text for labels and tooltips
            label=fr_text(pl.col("grade_pct"), 1),
            start_text=fr_text(pl.col("start_km"), 2),
            end_text=fr_text(pl.col("end_km"), 2),
        )
    )
    color_scale = alt.Scale(
        domain=[-FULL_COLOR_GRADE, 0, FULL_COLOR_GRADE],
        range=[f"rgb{DESCENT_RGB}", f"rgb{NEUTRAL_RGB}", f"rgb{CLIMB_RGB}"],
        clamp=True,
    )

    room = 3  # % above and below the bars, so the labels are not cut off
    low, high = data.select(
        low=pl.col("grade_pct").min().clip(upper_bound=0) - room,
        high=pl.col("grade_pct").max().clip(lower_bound=0) + room,
    ).row(0)
    y_scale = alt.Scale(domain=[low, high])

    def labels(sign: Literal[">=", "<"], baseline: Literal["bottom", "top"], dy: int) -> alt.Chart:
        """Grade written above climbing bars (sign ">=") or below descending bars (sign "<")."""
        mark = alt.MarkDef("text", baseline=baseline, dy=dy, fontSize=11, color=TEXT_COLOR)
        return (
            alt.Chart(data, mark=mark)
            .encode(x="mid_km:Q", y=alt.Y("grade_pct:Q", scale=y_scale), text="label:N")
            .transform_filter(f"datum.grade_pct {sign} 0")
        )

    bars = alt.Chart(data, mark=alt.MarkDef("bar", stroke="white", strokeWidth=0.5)).encode(
        x=alt.X("start_km:Q", title="Distance (km)", axis=FR_AXIS),
        x2="end_km:Q",
        y=alt.Y("grade_pct:Q", title="Pente moyenne (%)", scale=y_scale, axis=FR_AXIS),
        y2=alt.datum(0),  # x/x2 make a ranged bar: it needs an explicit 0 % base
        color=alt.Color("grade_pct:Q", scale=color_scale, legend=None),
        tooltip=[
            alt.Tooltip("start_text:N", title="Début (km)"),
            alt.Tooltip("end_text:N", title="Fin (km)"),
            alt.Tooltip("label:N", title="Pente moyenne (%)"),
        ],
    )
    chart = alt.layer(bars, labels(">=", "bottom", -3), labels("<", "top", 3)).properties(height=320)
    st.altair_chart(chart, alt="Pente moyenne par tranche de distance")


def fr(value: float, decimals: int = 0) -> str:
    """Number rounded to `decimals`, with a French decimal comma."""
    return f"{value:.{decimals}f}".replace(".", ",")


def fr_text(column: pl.Expr, decimals: int) -> pl.Expr:
    """Polars version of `fr`, for a whole column."""
    return column.round(decimals).cast(pl.String).str.replace(".", ",", literal=True)


def duration(seconds: float) -> str:
    """Duration rounded to the nearest minute: "1 h 45"."""
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02}"


def pace(speed_kmh: float) -> str:
    """Pace in min/km rounded to the nearest second, as Strava shows it."""
    seconds = round(3600 / speed_kmh)
    return f"{seconds // 60}:{seconds % 60:02} /km"


# Speed and GAP are stored unrounded: the inputs only round for display, so pace and time stay exact.
def sync_gap(race: Race) -> None:
    """Speed input changed: update the GAP so both give the same total time."""
    st.session_state.gap = race.gap_from_speed(st.session_state.speed)


def sync_speed(race: Race) -> None:
    """GAP input changed: update the speed so both give the same total time."""
    st.session_state.speed = race.speed_from_gap(st.session_state.gap)


def grade_table(df: pl.DataFrame, column_config: dict, alt: str) -> None:
    """Show a table with each whole row coloured by its grade (French decimal comma on every float column)."""
    styled = df.to_pandas().style.apply(grade_row_style, axis=1)
    for column in df.columns:
        if df.schema[column] == pl.Float64:
            styled = styled.format(lambda value: fr(value, 1), subset=[column])
    # !important and the stDataFrame prefix: the Streamlit theme otherwise overrides these rules
    df_sel = '[data-testid="stDataFrame"]'
    styled = cast(Styler, styled).set_table_styles(
        [
            # uniform background: no alternating white rows
            {
                "selector": f"{df_sel} tbody tr:nth-child(even)",
                "props": [("background-color", "rgba(0, 0, 0, 0) !important")],
            },
            {"selector": f"{df_sel} tbody tr:hover", "props": [("background-color", "rgba(0, 0, 0, 0) !important")]},
            # narrower than the page, larger bold font
            {
                "selector": f"{df_sel} table",
                "props": [
                    ("width", "70% !important"),
                    ("max-width", "100% !important"),
                    ("font-size", "17px !important"),
                ],
            },
            # centred, bold values
            {
                "selector": f"{df_sel} th, {df_sel} td",
                "props": [
                    ("text-align", "center !important"),
                    ("font-weight", "bold !important"),
                    ("font-size", "17px !important"),
                    ("padding", "6px 14px !important"),
                ],
            },
        ]
    )
    st.dataframe(
        styled,
        hide_index=True,
        width="stretch",  # the table CSS (70%) then applies to the full page width
        height="content",  # no 10-row cap: show every row, no inner scroll
        column_config={**column_config, "grade_pct": "Pente moyenne (%)"},
        alt=alt,
    )


SOURCES = """
**Pente moyenne** : dénivelé net de la tranche (altitude d'arrivée − altitude de départ) divisé par sa distance.
Une pente négative est une descente.

**Allure ajustée selon la pente (VAP)** : l'allure équivalente sur terrain plat
([Strava, « Qu'est-ce que l'allure ajustée selon la pente (VAP) ? »](https://support.strava.com/fr/articles/15402117-qu-est-ce-que-l-allure-ajustee-selon-la-pente-vap-sur-strava)).

**Vitesse moyenne ↔ VAP moyenne** : on passe de l'une à l'autre avec la *distance ajustée selon la pente*
(« Grade Adjusted Distance » dans les exports Strava), c'est-à-dire la distance où chaque portion est pondérée par
son facteur VAP. VAP moyenne = vitesse moyenne × distance ajustée ÷ distance réelle. Les deux donnent donc le même
temps estimé (distance ÷ vitesse moyenne).

**Répartition du temps** (tableau par tranche de temps) : on suppose la VAP constante, c'est-à-dire le même effort
partout. La vitesse réelle baisse donc en montée et augmente dans les descentes modérées.

**Modèle de VAP** : depuis 2017, Strava calcule la VAP avec un modèle construit à partir des données de fréquence
cardiaque de millions de courses ([Strava Engineering, « An Improved GAP Model », 2017](https://medium.com/strava-engineering/an-improved-gap-model-8b07ae8886c3)).
Strava ne publie pas la formule. On utilise la table de facteurs reconstituée par rétro-ingénierie par Aaron Schroeder
([article](https://aaron-schroeder.github.io/reverse-engineering/grade-adjusted-pace.html),
[code, licence MIT](https://github.com/aaron-schroeder/specialsauce/blob/master/specialsauce/sources/strava.py)),
interpolée entre −45 % et +45 %. On y retrouve le comportement décrit par Strava : le gain en descente plafonne
vers −10 %, puis les descentes plus raides ralentissent.

**Limites** : comme la VAP de Strava, le calcul ne tient compte ni de la technicité du terrain ni de la météo.
"""

st.set_page_config(page_title="Analyse de course", layout="wide")
# Global zoom +15 %: Streamlit sizes everything in rem, so scaling the root font size scales it all
st.markdown("<style>html { font-size: 115%; }</style>", unsafe_allow_html=True)
race = Race.from_gpx(GPX_FILE)

# Speed and GAP live in session state so they can stay in sync
if "gap" not in st.session_state:
    st.session_state.gap = DEFAULT_GAP_KMH
    st.session_state.speed = race.speed_from_gap(DEFAULT_GAP_KMH)

# The race: course facts only, nothing estimated
st.title(race.name)
c1, c2, c3 = st.columns(3)
c1.metric("Distance", f"{fr(race.distance_km, 1)} km")
c2.metric("Dénivelé positif", f"{fr(race.elevation_gain)} m")
c3.metric("Altitude max", f"{fr(race.max_elevation)} m")

st.iframe(FINISHERS_TRACE_URL, height=850, alt="Carte interactive Finishers du parcours")
st.caption(f"Carte et profil officiels publiés par [Finishers]({FINISHERS_RACE_URL}) · © Finishers")

st.subheader("Pente moyenne par distance")
st.caption(
    f"Barres colorées selon la pente : bleu (descente) → sable (plat) → rouge (montée), plein à ±{FULL_COLOR_GRADE} %"
)
km = st.number_input("Taille des tranches (km)", value=1.0, min_value=0.1, step=0.5, format="%.1f", width=300)
grade_histogram(race.grade_by_distance(km), km, race.distance_km)

# My race: everything that depends on my pace
st.header("Ma course")
speed_col, gap_col, time_col = st.columns(3)
speed_col.number_input(
    "Vitesse moyenne (km/h)", key="speed", min_value=1.0, step=0.1, format="%.1f", on_change=sync_gap, args=(race,)
)
speed_col.caption(f"Allure : {pace(st.session_state.speed)}")
gap_col.number_input(
    "Allure ajustée selon la pente, VAP (km/h)",
    key="gap",
    min_value=1.0,
    step=0.1,
    format="%.1f",
    on_change=sync_speed,
    args=(race,),
)
gap_col.caption(f"VAP : {pace(st.session_state.gap)}")
time_col.metric("Temps estimé", duration(race.total_time(st.session_state.speed)))  # same with speed or GAP

st.subheader("Pente moyenne par temps")
st.caption(
    "À VAP constante : la vitesse réelle baisse en montée et augmente en descente modérée. "
    "Sur tapis roulant, réglez la pente et la vitesse de chaque tranche et tenez-la jusqu'au début de la suivante. "
    f"Texte coloré selon la pente : bleu (descente) → sable (plat) → rouge (montée), plein à ±{FULL_COLOR_GRADE} %."
)
minutes = st.number_input("Taille des tranches (min)", value=1, min_value=1, step=1, width=300)
pct = st.slider("Séance d'entraînement (% de la course)", min_value=1, max_value=100, value=100, step=1)
session = race.scaled(pct / 100)
sc1, sc2, sc3, sc4 = st.columns(4)
sc1.metric("Distance", f"{fr(session.distance_km, 1)} km")
sc2.metric("Dénivelé positif", f"{fr(session.elevation_gain)} m")
sc3.metric("Temps estimé", duration(session.total_time(st.session_state.gap, "gap")))
sc4.metric("Vitesse moyenne équivalente", f"{fr(session.speed_from_gap(st.session_state.gap), 1)} km/h")
st.markdown(
    f"<p style='font-size: 1.3rem;'>Séance à <b>{pct} %</b> "
    f"({'course entière' if pct == 100 else f'mêmes pentes, distance et temps × {pct} %'}) : "
    f"<b>{fr(session.distance_km, 1)} km</b>, D+ <b>{fr(session.elevation_gain)} m</b>, "
    f"temps estimé <b>{duration(session.total_time(st.session_state.gap, 'gap'))}</b> "
    f"à VAP {fr(st.session_state.gap, 1)} km/h ({pace(st.session_state.gap)}), "
    f"vitesse moyenne équivalente <b>{fr(session.speed_from_gap(st.session_state.gap), 1)} km/h</b>.</p>",
    unsafe_allow_html=True,
)
grade_table(
    session.grade_by_time(st.session_state.gap, "gap", minutes).select("start", "grade_pct", "speed_kmh", "gap_kmh"),
    {"start": "Début", "speed_kmh": "Vitesse (km/h)", "gap_kmh": "VAP (km/h)"},
    alt="Pente, vitesse et VAP par tranche de temps — réglages du tapis roulant",
)

with st.expander("Méthode et sources"):
    st.markdown(SOURCES)
