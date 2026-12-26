import re
from collections import defaultdict
from pathlib import Path
import pandas as pd

from config import DATA_FOLDER, REQUIRED_COLUMNS


def load_datasets(folder: Path = DATA_FOLDER) -> dict:
    if not folder.exists():
        print(f"Data folder not found: {folder}")
        return {}

    csv_files = sorted(folder.glob("*.csv"))
    print(f"Total .csv files in {folder}: {len(csv_files)}")

    datasets = {}
    for file in csv_files:
        try:
            df = pd.read_csv(file, sep=";", decimal=",", encoding="utf-8-sig")
        except Exception as err:
            print(f"Skipping {file.name} - Read error: {err}")
            continue

        df.columns = df.columns.str.strip()
        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            print(f"Skipping {file.name} - Missing columns: {missing}")
            continue

        df = df[REQUIRED_COLUMNS].copy()
        for col in REQUIRED_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # shortcut: dropna() drops rows with NaN instead of filling 0; switch to fillna(0) if zero-imputation is needed
        df = df.dropna().reset_index(drop=True)
        if df.empty:
            print(f"Skipping {file.name} - No valid rows.")
            continue

        datasets[file.stem] = df
        print(f"Cleaned & imported: {file.name} ({len(df)} valid rows)")

    return datasets


def group_datasets_by_params(datasets: dict) -> dict:
    """Group trials by stripping trailing _DATA<n> or ' v<n>' suffixes."""
    grouped = defaultdict(dict)
    for sample_name, df in datasets.items():
        key = re.sub(r"(?:_DATA\d+|\s+v\d+)$", "", sample_name, flags=re.IGNORECASE).strip()
        grouped[key][sample_name] = df
    return dict(grouped)


def save_cleaned_individual(sample_name: str, df: pd.DataFrame, cleaned_dir: Path) -> Path:
    out = cleaned_dir / f"{sample_name}_cleaned.csv"
    df.to_csv(out, index=False)
    return out


def save_cleaned_grouped(group_name: str, trials: dict, cleaned_dir: Path) -> Path:
    combined = []
    for trial_name, df_trial in trials.items():
        df_copy = df_trial.copy()
        df_copy.insert(0, "Trial", trial_name)
        combined.append(df_copy)
    out = cleaned_dir / f"{group_name}_grouped_cleaned.csv"
    pd.concat(combined, ignore_index=True).to_csv(out, index=False)
    return out
