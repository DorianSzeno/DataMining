# merge_happiness_data.py

import pandas as pd
import os

DATA_DIR = "data/cleaned"
YEARS = [2020, 2021, 2022, 2023, 2024]
OUTPUT_FILE = os.path.join(DATA_DIR, "merged_happiness.csv")

def merge_happiness_data():
    merged_df = pd.DataFrame()

    for year in YEARS:
        file_path = os.path.join(DATA_DIR, f"happiness_{year}_cleaned.csv")
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            continue

        print(f"🔄 Loading {file_path}...")
        df = pd.read_csv(file_path)
        df["Year"] = year  # Jahr als Spalte hinzufügen
        merged_df = pd.concat([merged_df, df], ignore_index=True)

    print(f"\nMerged {len(merged_df)} rows.")
    merged_df.to_csv(OUTPUT_FILE, index=False)
    print(f"💾 Saved merged data to {OUTPUT_FILE}")

if __name__ == "__main__":
    merge_happiness_data()