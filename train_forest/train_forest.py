# train_forest.py
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, make_scorer
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
import joblib
import shap

# --- konsistenter, heller Hintergrund für alle Plots ---
mpl.rcParams["figure.facecolor"] = "white"
mpl.rcParams["savefig.facecolor"] = "white"

# ----------------- Konfiguration -----------------
DATA_DIR = Path("data/cleaned")
TRAIN_YEARS = (2020, 2021, 2022, 2023)
TEST_YEAR = 2024

FEATURES_MAP = {
    "GDP per Capita": "GDP per capita",
    "Social Support": "Social support",
    "Life Expectancy": "Life expectancy",
    "Freedom": "Freedom",
    "Generosity": "Generosity",
    "Perceptions of Corruption": "Corruption",
}
ORDER = [
    "GDP per capita",
    "Social support",
    "Life expectancy",
    "Freedom",
    "Generosity",
    "Corruption",
]
TARGET_OLD = "Happiness Score"
TARGET = "Happiness"

MODEL_NAME = "RandomForest"
N_ESTIMATORS = 100
MAX_DEPTH = None
RANDOM_STATE = 42


# ----------------- Helper -----------------
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def load_years(data_dir: Path, years) -> pd.DataFrame:
    frames = []
    for y in years:
        f = data_dir / f"happiness_{y}_cleaned.csv"
        df = pd.read_csv(f)
        df = df.rename(columns=FEATURES_MAP)
        if TARGET_OLD in df.columns:
            df = df.rename(columns={TARGET_OLD: TARGET})
        df["Year"] = y
        frames.append(df[["Country", "Year"] + ORDER + [TARGET]])
    out = pd.concat(frames, ignore_index=True)
    # fehlende Werte entfernen
    out = out.dropna(subset=ORDER + [TARGET])
    return out


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


# ----------------- Training / Evaluation -----------------
def train_and_eval():
    # Daten laden
    df_train = load_years(DATA_DIR, TRAIN_YEARS)
    df_test = load_years(DATA_DIR, (TEST_YEAR,))

    X_train = df_train[ORDER].copy()
    y_train = df_train[TARGET].copy()
    X_test = df_test[ORDER].copy()
    y_test = df_test[TARGET].copy()

    # Scaler: fit nur auf Train
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=ORDER, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=ORDER, index=X_test.index
    )

    # Modell
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # CV (nur Trainjahre)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_r2 = cross_val_score(
        model, X_train_scaled, y_train, cv=cv, scoring=make_scorer(r2_score)
    )
    cv_mae = -cross_val_score(
        model, X_train_scaled, y_train, cv=cv, scoring="neg_mean_absolute_error"
    )

    # Fit
    model.fit(X_train_scaled, y_train)

    # Test (Holdout-Jahr)
    y_pred = model.predict(X_test_scaled)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)

    print(f"\n== {MODEL_NAME} | Train {TRAIN_YEARS} -> Test {TEST_YEAR} ==")
    print(f"MAE (Test): {test_mae:.3f}")
    print(f"R²  (Test): {test_r2:.3f}")
    print(f"MAE (CV):   {cv_mae.mean():.3f}  (±{cv_mae.std():.3f})")
    print(f"R²  (CV):   {cv_r2.mean():.3f}  (±{cv_r2.std():.3f})")

    # ----------------- Outputs / Plots -----------------
    out_dir = Path("comparison") / str(TEST_YEAR) / f"model-{_slug(MODEL_NAME)}"
    ensure_dir(out_dir)

    # Residuals Plot (unter zwei Namen speichern)
    residuals = y_test - y_pred
    plt.figure(figsize=(7, 4))
    plt.scatter(y_pred, residuals, alpha=0.65)
    plt.axhline(0, color="red", linestyle="--", linewidth=1)
    plt.xlabel("Predicted Happiness")
    plt.ylabel("Residuals")
    plt.title(f"Residuals vs Predicted ({MODEL_NAME})")
    plt.tight_layout()
    plt.savefig(out_dir / "residuals.png", dpi=300)
    plt.savefig(out_dir / "residuals_plot.png", dpi=300)
    plt.close()

    # ----------------- SHAP -----------------
    try:
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(X_test_scaled)  # (n, p) bei Regression
        vals = np.asarray(vals)

        # Beeswarm
        shap.summary_plot(vals, X_test_scaled, feature_names=ORDER, show=False)
        plt.tight_layout()
        plt.savefig(
            out_dir / "shap_beeswarm.png", dpi=300, bbox_inches="tight", pad_inches=0.25
        )
        plt.close()

        # Beispielinstanz: größte Summe |SHAP|
        sample_idx = int(np.argmax(np.abs(vals).sum(axis=1)))

        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = np.asarray(base).reshape(-1)[0]

        sv = shap.Explanation(
            values=vals[sample_idx],
            base_values=base,
            data=X_test_scaled.iloc[sample_idx, :].values,
            feature_names=ORDER,
        )

        # Waterfall (PNG)
        shap.plots.waterfall(sv, max_display=6, show=False)
        plt.tight_layout()
        plt.savefig(
            out_dir / "waterfall_plot_sample_0.png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.25,
        )
        plt.close()

        # Force Plot als PNG (matplotlib=True zeichnet in das aktuelle Figure)
        try:
            plt.figure(figsize=(10, 2.6), dpi=240)
            shap.plots.force(sv, matplotlib=True, show=False)
            plt.tight_layout()
            plt.gcf().savefig(
                out_dir / "force_plot_sample_0.png",
                bbox_inches="tight",
                pad_inches=0.25,
            )
            plt.close(plt.gcf())
        except Exception:
            # ältere API
            plt.figure(figsize=(10, 2.6), dpi=240)
            shap.force_plot(
                base,
                vals[sample_idx],
                X_test_scaled.iloc[sample_idx, :],
                matplotlib=True,
                show=False,
            )
            plt.tight_layout()
            plt.gcf().savefig(
                out_dir / "force_plot_sample_0.png",
                bbox_inches="tight",
                pad_inches=0.25,
            )
            plt.close(plt.gcf())

        # Interaktive HTML-Version (optional)
        try:
            fp = shap.plots.force(sv)  # interaktiv
            shap.save_html(str(out_dir / "force_plot_sample_0.html"), fp)
        except Exception:
            pass

    except Exception as e:
        print(f"SHAP generation failed: {e}")

    # Modell + Scaler speichern
    joblib.dump(model, out_dir / "model_random_forest.pkl")
    joblib.dump(scaler, out_dir / "scaler.pkl")

    # Rückgabe für CSV-Aggregation
    return {
        "Year": TEST_YEAR,
        "Model": MODEL_NAME,
        "MAE (Test)": float(test_mae),
        "R² (Test)": float(test_r2),
        "MAE (CV)": float(cv_mae.mean()),
        "R² (CV)": float(cv_r2.mean()),
    }


# ----------------- main -----------------
if __name__ == "__main__":
    res = train_and_eval()
    results_csv = Path("comparison") / "results_all_years.csv"
    results_csv.parent.mkdir(exist_ok=True, parents=True)
    row = pd.DataFrame([res])
    if results_csv.exists():
        df_old = pd.read_csv(results_csv)
        df_old = df_old[
            ~((df_old["Year"] == res["Year"]) & (df_old["Model"] == res["Model"]))
        ]
        df_new = pd.concat([df_old, row], ignore_index=True)
        df_new.to_csv(results_csv, index=False)
    else:
        row.to_csv(results_csv, index=False)
    print(f"\n📄 Ergebnisse aktualisiert: {results_csv}")