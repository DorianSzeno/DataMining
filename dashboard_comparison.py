# dashboard_comparison.py
# ------------------------------------------------------------
# 🌍 Happiness Model Dashboard (2020–2024)
# Zeigt Metriken aus results_all_years.csv + SHAP-Visualisierungen je Jahr/Modell.
#
# Erwartete Struktur:
# comparison/
#   results_all_years.csv
#   <YEAR>/
#     model-linear-regression/
#       shap_beeswarm.png
#       waterfall_plot_sample_0.png
#       (optional) pred_vs_true.png, residuals.png
#     model-decision-tree/
#     model-randomforest/
# ------------------------------------------------------------

from pathlib import Path
import re
import pandas as pd
import streamlit as st

# =============== Konfiguration ===============
st.set_page_config(
    page_title="Happiness Model Dashboard",
    layout="wide",
    page_icon="🌍",
)

RESULTS_PATH = Path("comparison") / "results_all_years.csv"
BASE_DIR = Path("comparison")

REQUIRED_COLS = [
    "Year", "Model",
    "MAE (Test)", "R² (Test)",
    "MAE (CV)", "R² (CV)",
]

# Ordnernamen der Trainer
MODEL_DIR_MAP = {
    "LinearRegression": "model-linear-regression",
    "DecisionTree":     "model-decision-tree",
    "RandomForest":     "model-randomforest",
}

def slugify_model(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")

@st.cache_data(show_spinner=False)
def load_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "Model" in df.columns:
        df["Model"] = df["Model"].astype(str).str.strip()
    if "Year" in df.columns:
        df["Year"] = df["Year"].astype(str).str.strip()
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        st.error(f"Fehlende Spalten in {csv_path.name}: {missing}")
        st.stop()
    return df

def model_dir_for(year: str, model_name: str) -> Path:
    mapped = MODEL_DIR_MAP.get(model_name)
    if mapped is None:
        mapped = f"model-{slugify_model(model_name)}"
    return BASE_DIR / str(year) / mapped

def file_exists(p: Path) -> bool:
    return p.exists() and p.is_file()

def has_core_plots(year: str, model: str) -> bool:
    mdir = model_dir_for(year, model)
    # Für die Auswahl reichen Beeswarm & Waterfall
    needed = ["shap_beeswarm.png", "waterfall_plot_sample_0.png"]
    return all((mdir / n).exists() for n in needed)

# =============== Header ===============
st.title("🌍 Vergleich der Glücklichkeitsmodelle (2020–2024)")
st.markdown("Wähle ein **Jahr** und ein **Modell**, um Metriken und **SHAP**-Visualisierungen zu sehen.")

# =============== Daten laden ===============
if not RESULTS_PATH.exists():
    st.error(f"CSV nicht gefunden: {RESULTS_PATH}. Erwartet wird `comparison/results_all_years.csv`.")
    st.stop()

df = load_results(RESULTS_PATH)

# =============== Sidebar: Filter ===============
with st.sidebar:
    st.header("⚙️ Einstellungen")

    all_years = sorted(df["Year"].unique().tolist())
    valid_years = [y for y in all_years if any(has_core_plots(y, m) for m in df["Model"].unique())]
    if not valid_years:
        st.error("Keine Visualisierungen gefunden. Bitte Trainingsskripte ausführen.")
        st.stop()

    default_year_index = max(0, len(valid_years) - 1)
    year = st.selectbox("Jahr", valid_years, index=default_year_index)

    year_df = df[df["Year"] == year]
    available_models = [m for m in sorted(year_df["Model"].unique()) if has_core_plots(year, m)]
    if not available_models:
        st.warning(f"Für {year} sind (noch) keine Visualisierungen vorhanden.")
        st.stop()

    model = st.selectbox("Modell", available_models, index=0)
    st.caption(f"Quelle: `{RESULTS_PATH}`")

# =============== Metriken ===============
row = year_df.loc[year_df["Model"] == model].iloc[0]

st.subheader(f"📈 Ergebnisse – {model} ({year})")
m1, m2, m3, m4 = st.columns(4)
m1.metric("MAE (Test)", f"{row['MAE (Test)']:.3f}")
m2.metric("R² (Test)",  f"{row['R² (Test)']:.3f}")
m3.metric("MAE (CV)",   f"{row['MAE (CV)']:.3f}")
m4.metric("R² (CV)",    f"{row['R² (CV)']:.3f}")

with st.expander("Details zur Ergebniszeile"):
    st.dataframe(row.to_frame(name="Wert"))

# =============== SHAP / Visuals ===============
st.subheader("💡 SHAP-Analyse & weitere Visualisierungen")

mdir = model_dir_for(year, model)
beeswarm_png   = mdir / "shap_beeswarm.png"
waterfall_png  = mdir / "waterfall_plot_sample_0.png"
pred_true_png  = mdir / "pred_vs_true.png"   # optional
residuals_png  = mdir / "residuals.png"      # optional

# Oben: Beeswarm | (Pred vs True ODER Residuals)
c1, c2 = st.columns(2)

if file_exists(beeswarm_png):
    c1.image(str(beeswarm_png), caption="SHAP Beeswarm Plot", use_container_width=True)
else:
    c1.info(f"Kein Beeswarm Plot gefunden:\n`{beeswarm_png}`")

if file_exists(pred_true_png):
    c2.image(str(pred_true_png), caption="Predicted vs. True", use_container_width=True)
elif file_exists(residuals_png):
    c2.image(str(residuals_png), caption="Residuals", use_container_width=True)
else:
    c2.info("Kein zusätzlicher Plot gefunden (pred_vs_true.png / residuals.png).")

# Unten: Waterfall groß (anstelle des Force-Plots)
st.markdown("### SHAP Waterfall Plot (Beispielinstanz)")
if file_exists(waterfall_png):
    st.image(str(waterfall_png), use_container_width=True)
else:
    st.info(f"Kein Waterfall Plot gefunden:\n`{waterfall_png}`")

# =============== Footer ===============
with st.expander("Hinweise zu Struktur & Reproduzierbarkeit"):
    st.markdown(
        """
**Erwartete Ordnerstruktur (Beispiel):**comparison/
results_all_years.csv
2023/
model-linear-regression/
shap_beeswarm.png
waterfall_plot_sample_0.png
(optional) pred_vs_true.png
(optional) residuals.png
model-decision-tree/
model-randomforest/**Warum gibt es kein 2020?**  
Im Rolling-Origin-Setup existiert für 2020 kein früheres Trainingsjahr → kein Out-of-Time-Test.  
Jahre **2021–2024** sind echte Holdouts.

**Troubleshooting**
- PNGs fehlen? Trainingsskripte (oder `orchestrate_rolling.py`) erneut ausführen.
- Danach: `streamlit cache clear` und Dashboard neu starten.
"""
    )