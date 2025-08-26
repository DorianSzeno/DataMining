import pandas as pd
from pathlib import Path

# ------------------ Einstellungen ------------------
DATA_DIR = Path("data/cleaned")
YEARS    = ["2020", "2021", "2022", "2023", "2024"]  # 2025/unknown bewusst ausgenommen

# Spalten vereinheitlichen
COL_MAP = {
    "Happiness Score": "Happiness",
    "GDP per Capita": "GDP per capita",
    "Social Support": "Social support",
    "Life Expectancy": "Life expectancy",
    "Freedom": "Freedom",
    "Generosity": "Generosity",
    "Perceptions of Corruption": "Corruption",
}

ORDER = [
    "GDP per capita", "Social support", "Life expectancy",
    "Freedom", "Generosity", "Corruption", "Happiness"
]

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

# ------------------ Laden & Zusammenführen ------------------
dfs = []
for y in YEARS:
    f = DATA_DIR / f"happiness_{y}_cleaned.csv"
    df = pd.read_csv(f)
    df = df.rename(columns=COL_MAP)
    dfs.append(df[["Country"] + ORDER])

df_all = pd.concat(dfs, ignore_index=True)
df_all = df_all.dropna(subset=ORDER, how="any")

# ------------------ Deskriptive Statistik ------------------
desc = df_all[ORDER].describe(percentiles=[.25, .75]).T
desc = desc.rename(columns={
    "count": "n", "mean": "Mean", "std": "SD",
    "min": "Min", "25%": "25%", "75%": "75%", "max": "Max"
})

# Runden & Typen
rounded = desc.copy()
rounded["n"] = rounded["n"].astype(int)
for c in ["Mean", "SD", "Min", "25%", "75%", "Max"]:
    rounded[c] = rounded[c].round(2)

# Reihenfolge & Indexname setzen
rounded = rounded.loc[ORDER]
rounded.index.name = "Variable"

# ------------------ CSV (sauber formatiert) ------------------
# CSV ist für Austausch; keine Ausrichtung möglich, aber Werte sind gerundet
rounded.to_csv(OUT_DIR / "table_3_1_summary.csv")

# ------------------ LaTeX (booktabs) ------------------
latex = rounded.to_latex(
    index=True,
    index_names=False,
    float_format="%.2f",
    column_format="lrrrrrrr",
    caption="Summary statistics of socioeconomic variables and happiness scores (2020--2024).",
    label="tab:summary_stats",
    escape=True,
    bold_rows=False,
    na_rep="",
    buf=None,
    multirow=False
)
# kleine Schönheitskorrektur: booktabs
latex = latex.replace(r"\toprule", r"\toprule").replace(r"\midrule", r"\midrule").replace(r"\bottomrule", r"\bottomrule")
(Path(OUT_DIR / "table_3_1_summary.tex")).write_text(latex, encoding="utf-8")

# ------------------ Markdown (rechtsbündig) ------------------
# requires: pip install tabulate
md = rounded.reset_index().to_markdown(
    index=False,
    tablefmt="github",
    colalign=("left","right","right","right","right","right","right","right")
)
(Path(OUT_DIR / "table_3_1_summary.md")).write_text(md + "\n", encoding="utf-8")

print("Fertig ✅  -> outputs/table_3_1_summary.csv, .tex, .md")
print("Gesamt n (Zeilen über alle Jahre):", int(desc["n"].sum()))