import os
import pandas as pd
from train_linear.train_linear import LinearTrainer
from train_tree.train_tree import TreeTrainer
from train_forest.train_forest import ForestTrainer

DATA_PATH = "data/cleaned/merged_happiness.csv"
YEARS = [2020, 2021, 2022, 2023, 2024]
MODELS = ["LinearRegression", "DecisionTree", "RandomForest"]

def get_filtered_data(csv_path, year):
    df = pd.read_csv(csv_path)
    return df[df["Year"] == year]

def run_model(model_name, df, year, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"data_{year}.csv")
    df.to_csv(csv_path, index=False)

    # Modell initialisieren
    if model_name == "LinearRegression":
        trainer = LinearTrainer(csv_path)
    elif model_name == "DecisionTree":
        trainer = TreeTrainer(csv_path, max_depth=5)
    elif model_name == "RandomForest":
        trainer = ForestTrainer(csv_path, n_estimators=100, max_depth=5)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Training & Auswertung
    trainer.load_data()
    trainer.preprocess()
    trainer.train()
    mae, r2, cv_mae, cv_r2 = trainer.evaluate()
    trainer.shap_analysis()
    trainer.save_model(output_path=os.path.join(out_dir, f"{model_name.lower()}_model.pkl"))

    return {
        "Year": year,
        "Model": model_name,
        "MAE (Test)": mae,
        "R² (Test)": r2,
        "MAE (CV)": cv_mae,
        "R² (CV)": cv_r2
    }

def main():
    all_results = []

    for year in YEARS:
        print(f"\n📅 Running models for year: {year}")
        df_year = get_filtered_data(DATA_PATH, year)

        if df_year.empty:
            print(f"⚠️ No data for year {year}. Skipping...")
            continue

        year_results = []
        for model in MODELS:
            try:
                out_dir = f"comparison/{year}/model-{model.lower()}"
                result = run_model(model, df_year, year, out_dir)
                year_results.append(result)
                all_results.append(result)
            except Exception as e:
                print(f"❌ Error in {model} for {year}: {e}")

        # Jahresergebnisse speichern (falls vorhanden)
        if year_results:
            pd.DataFrame(year_results).to_csv(f"comparison/{year}/results_{year}.csv", index=False)

    # Gesamtergebnis speichern
    if all_results:
        pd.DataFrame(all_results).to_csv("comparison/results_all_years.csv", index=False)
        print("\n✅ Comparison complete. All results saved to /comparison")
    else:
        print("\n⚠️ No models were successfully trained.")

if __name__ == "__main__":
    main()