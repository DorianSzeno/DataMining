import pandas as pd
import os
import re

# Hilfsfunktion zum Vereinheitlichen der Spaltennamen
def normalize_colname(name):
    return str(name).strip().lower()

# Mapping mit allen möglichen Aliasen pro Spalte
COLUMN_ALIASES = {
    'Country': ['country name', 'country'],
    'Happiness Score': ['ladder score', 'happiness score'],
    'GDP per Capita': ['explained by: log gdp per capita', 'explained by: gdp per capita'],
    'Social Support': ['explained by: social support'],
    'Life Expectancy': ['explained by: healthy life expectancy'],
    'Freedom': ['explained by: freedom to make life choices'],
    'Generosity': ['explained by: generosity'],
    'Perceptions of Corruption': ['explained by: perceptions of corruption'],
}

# Mapping für Dateien ohne Jahr im Namen
FILENAME_YEAR_MAP = {
    "WHR20_Data_Figure_2.1.xls": 2020,
    "WHR21_Data_Figure_2.1.xls": 2021,
    "WHR22_Data_Figure_2.1.xls": 2022,
    "WHR23_Data_Figure_2.1.xls": 2023,
    "WHR24_Data_Figure_2.1.xls": 2024,
    "WHR25_Data_Figure_2.1.xlsx": 2025,
}

def extract_year_from_filename(filename):
    # Jahr aus Dateinamen extrahieren
    match = re.search(r'20\d{2}', filename)
    if match:
        return int(match.group(0))
    return FILENAME_YEAR_MAP.get(filename, None)

def clean_excel_file(input_path, output_path):
    print(f"🔄 Loading {input_path}...")

    file_ext = os.path.splitext(input_path)[1]
    engine = "openpyxl" if file_ext == ".xlsx" else "xlrd"

    try:
        df = pd.read_excel(input_path, engine=engine)
    except Exception as e:
        print(f"❌ Could not read {input_path}: {e}")
        return

    # Spaltennamen normalisieren
    df.columns = [normalize_colname(c) for c in df.columns]

    # Dynamisches Mapping erstellen
    col_map_norm = {}
    for target_col, aliases in COLUMN_ALIASES.items():
        found_alias = next((a for a in aliases if normalize_colname(a) in df.columns), None)
        if found_alias:
            col_map_norm[normalize_colname(found_alias)] = target_col

    # Fehlende Spalten prüfen
    missing_cols = [t for t in COLUMN_ALIASES.keys() if t not in col_map_norm.values()]
    if missing_cols:
        print(f"⚠️  Skipped {input_path} — missing: {missing_cols}")
        print(f"ℹ️  Verfügbare Spalten: {df.columns.tolist()}")
        return

    # Daten auf Zielspalten reduzieren und umbenennen
    df_cleaned = df[list(col_map_norm.keys())].rename(columns=col_map_norm)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_cleaned.to_csv(output_path, index=False)
    print(f"✅ Saved: {output_path}")

def batch_clean_all_files(source_dir="data", target_dir="data/cleaned"):
    for filename in os.listdir(source_dir):
        if filename.endswith(".xls") or filename.endswith(".xlsx"):
            year = extract_year_from_filename(filename)
            if year is None:
                print(f"⚠️  Skipped {filename} — unable to determine year.")
                continue

            input_path = os.path.join(source_dir, filename)
            output_path = os.path.join(target_dir, f"happiness_{year}_cleaned.csv")
            clean_excel_file(input_path, output_path)

if __name__ == "__main__":
    batch_clean_all_files()