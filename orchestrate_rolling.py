# orchestrate_rolling.py
import sys, os, importlib
from pathlib import Path
import pandas as pd

# Stelle sicher, dass das Projekt-Root im Pfad ist
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "comparison" / "results_all_years.csv"
RESULTS.parent.mkdir(parents=True, exist_ok=True)

# Helper: (Year, Model) Zeile in CSV ersetzen/anhängen
def upsert_row(row: dict):
    if RESULTS.exists():
        df = pd.read_csv(RESULTS)
        mask = (df["Year"].astype(str) == str(row["Year"])) & (df["Model"] == row["Model"])
        df = df.loc[~mask]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(RESULTS, index=False)

def main():
    # Trainer-Module sauber laden (Dateien IN den Paketen)
    lin_mod   = importlib.import_module("train_linear.train_linear")
    tree_mod  = importlib.import_module("train_tree.train_tree")
    forest_mod= importlib.import_module("train_forest.train_forest")

    rows = []
    for test_year in (2021, 2022, 2023, 2024):
        train_years = tuple(y for y in (2020, 2021, 2022, 2023) if y < test_year)

        # Parameter am Modul setzen
        for m in (lin_mod, tree_mod, forest_mod):
            m.TRAIN_YEARS = train_years
            m.TEST_YEAR   = test_year

        # Lauf starten
        rows.append(lin_mod.train_and_eval())
        rows.append(tree_mod.train_and_eval())
        rows.append(forest_mod.train_and_eval())

    # CSV konsolidieren
    for r in rows:
        upsert_row(r)

    print(f"✅ Fertig. Ergebnisse in {RESULTS}")

if __name__ == "__main__":
    main()