# Gramaglia 2027

Analyse du Trail de la Tête de Chien (Monaco Run Gramaglia, 17 km, 13 février 2027) à partir de son GPX :
pente moyenne par tranche de distance et par tranche de temps, selon une vitesse moyenne ou une VAP (Strava).

```powershell
uv run streamlit run src/gramaglia_2027/app.py   # app
uv run gramaglia-2027                            # export Excel (race_analysis.xlsx)
uv run ruff format; uv run ruff check; uv run ty check
```
