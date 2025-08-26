# train_tree.py
from pathlib import Path
import re
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, make_scorer
from sklearn.preprocessing import StandardScaler
import joblib
import shap

# ----------------- Konfiguration -----------------
DATA_DIR = Path("data/cleaned")
TRAIN_YEARS = (2020, 2021, 2022, 2023)
TEST_YEAR = 2024

COL_MAP = {
    "Happiness Score": "Happiness",
    "GDP per Capita": "GDP per capita",
    "Social Support": "Social support",
    "Life Expectancy": "Life expectancy",
    "Freedom": "Freedom",
    "Generosity": "Generosity",
    "Perceptions of Corruption": "Corruption",
}
FEATURES = ["GDP per capita","Social support","Life expectancy","Freedom","Generosity","Corruption"]
TARGET = "Happiness"

MODEL_NAME = "Decision Tree"       # Dashboard-Ordner: model-decision-tree
CSV_MODEL_NAME = "DecisionTree"    # Spalte "Model" in results_all_years.csv
RANDOM_STATE = 42
MAX_DEPTH = None  # setze z.B. auf 5, wenn du beschneiden willst

# ----------------- Helper -----------------
def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_years(years):
    frames = []
    for y in years:
        f = DATA_DIR / f"happiness_{y}_cleaned.csv"
        df = pd.read_csv(f).rename(columns=COL_MAP)
        df["Year"] = y
        frames.append(df[["Country","Year"] + FEATURES + [TARGET]])
    out = pd.concat(frames, ignore_index=True).dropna(subset=FEATURES + [TARGET])
    return out

# ----------------- Training -----------------
def train_and_eval():
    # Daten laden
    df_train = load_years(TRAIN_YEARS)
    df_test  = load_years((TEST_YEAR,))

    X_train = df_train[FEATURES].copy()
    y_train = df_train[TARGET].copy()
    X_test  = df_test[FEATURES].copy()
    y_test  = df_test[TARGET].copy()

    # Scaler nur auf Train fitten (kein Leakage)
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURES, index=X_train.index)
    X_test_s  = pd.DataFrame(scaler.transform(X_test), columns=FEATURES, index=X_test.index)

    # Modell
    model = DecisionTreeRegressor(max_depth=MAX_DEPTH, random_state=RANDOM_STATE)

    # CV nur auf Train
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_r2  = cross_val_score(model, X_train_s, y_train, cv=cv, scoring=make_scorer(r2_score))
    cv_mae = -cross_val_score(model, X_train_s, y_train, cv=cv, scoring="neg_mean_absolute_error")

    # Fit auf gesamten Trainjahren
    model.fit(X_train_s, y_train)

    # Test (Holdout 2024)
    y_pred = model.predict(X_test_s)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2  = r2_score(y_test, y_pred)

    print(f"\n== {MODEL_NAME} | Train {TRAIN_YEARS} -> Test {TEST_YEAR} ==")
    print(f"MAE (Test): {test_mae:.3f}")
    print(f"R²  (Test): {test_r2:.3f}")
    print(f"MAE (CV):   {cv_mae.mean():.3f}  (±{cv_mae.std():.3f})")
    print(f"R²  (CV):   {cv_r2.mean():.3f}  (±{cv_r2.std():.3f})")

    # ----------------- Outputs / Plots -----------------
    out_dir = Path("comparison") / str(TEST_YEAR) / f"model-{slugify(MODEL_NAME)}"
    ensure_dir(out_dir)

    # Residuals Plot
    residuals = y_test - y_pred
    plt.figure(figsize=(6,4))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Happiness")
    plt.ylabel("Residuals")
    plt.title(f"Residuals vs Predicted ({MODEL_NAME})")
    plt.tight_layout()
    plt.savefig(out_dir / "residuals.png", dpi=300)
    plt.close()

    # SHAP (TreeExplainer für Baum-Modelle)
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_s)

        # Beeswarm
        shap.summary_plot(shap_values, X_test_s, feature_names=FEATURES, show=False)
        plt.tight_layout()
        plt.savefig(out_dir / "shap_beeswarm.png", dpi=300, bbox_inches="tight")
        plt.close()

        # Waterfall (erste Instanz)
        try:
            sv0 = shap.Explanation(
                values=shap_values[0],
                base_values=explainer.expected_value,
                data=X_test_s.iloc[0, :],
                feature_names=FEATURES
            )
            shap.plots.waterfall(sv0, max_display=6, show=False)
            plt.tight_layout()
            plt.savefig(out_dir / "waterfall_plot_sample_0.png", dpi=300, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"Waterfall plot failed: {e}")

        # Force Plot (HTML)
        try:
            fp = shap.force_plot(explainer.expected_value, shap_values[0], X_test_s.iloc[0, :], matplotlib=False)
            shap.save_html(str(out_dir / "force_plot_sample_0.html"), fp)
        except Exception as e:
            print(f"Force plot HTML export failed: {e}")

    except Exception as e:
        print(f"SHAP generation failed: {e}")

    # Modelle & Scaler sichern
    joblib.dump(model, out_dir / "model_decision_tree.pkl")
    joblib.dump(scaler, out_dir / "scaler.pkl")

    # Rückgabe für Aggregations-CSV
    return {
        "Year": TEST_YEAR,
        "Model": CSV_MODEL_NAME,
        "MAE (Test)": float(test_mae),
        "R² (Test)":  float(test_r2),
        "MAE (CV)":   float(cv_mae.mean()),
        "R² (CV)":    float(cv_r2.mean())
    }

# ----------------- main -----------------
if __name__ == "__main__":
    res = train_and_eval()
    results_csv = Path("comparison") / "results_all_years.csv"
    results_csv.parent.mkdir(parents=True, exist_ok=True)

    row = pd.DataFrame([res])
    if results_csv.exists():
        old = pd.read_csv(results_csv)
        # vorhandene Zeile (Year, Model) ersetzen
        mask = (old["Year"].astype(str) == str(res["Year"])) & (old["Model"] == res["Model"])
        old = old.loc[~mask]
        new = pd.concat([old, row], ignore_index=True)
        new.to_csv(results_csv, index=False)
    else:
        row.to_csv(results_csv, index=False)

    print(f"\n📄 Ergebnisse aktualisiert: {results_csv}")