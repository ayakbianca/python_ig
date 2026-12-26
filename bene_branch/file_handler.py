import re
from pathlib import Path
import numpy as np
import pandas as pd

# Location of data
main_folder = Path(r"C:\Users\bened\Institut Teknologi Bandung\Haykal Naefta Fatiha - Metode Komputasi\Raw Data Modul 04\Raw Data CSV")
output_folder = main_folder / "Processed_Dataset"

REQUIRED_COLUMNS = [
    "Time t / s",
    "Voltage U_A1 / V",
    "Voltage U_B1 / V",
    "Collector current I_A / nA",
    "Acceleration voltage U_B / V"
]

ZERO_TO_NULL_COLS = [
    "Voltage U_A1 / V",
    "Voltage U_B1 / V",
    "Collector current I_A / nA",
    "Acceleration voltage U_B / V"
]

# File detection in folder
csv_files = list(main_folder.glob("*.csv"))
for file in csv_files:
    print(file.name)
print(f"Total .csv files: {len(csv_files)}")

# Import data and validation processes
def read_lab_csv(file_path: Path, required_cols: list) -> pd.DataFrame:
    """
    Reads CASSY Lab CSV exports, extracts raw metadata lines, normalizes decimals,
    and converts missing-data zeros to NaN (null).
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = [f.readline() for _ in range(15)]

    header_row = 0
    sep = ","
    for idx, line in enumerate(raw_lines):
        if "Time t / s" in line or "Acceleration voltage U_B / V" in line:
            header_row = idx
            sep = ";" if line.count(";") >= 4 else ","
            break

    df = pd.read_csv(
        file_path,
        sep=sep,
        skiprows=header_row,
        index_col=False,
        engine="python",
        encoding="utf-8",
        encoding_errors="replace"
    )

    df.columns = [str(c).strip().strip('"') for c in df.columns]
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    for col in required_cols:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Change missing data from 0 to null (NaN)
    for col in ZERO_TO_NULL_COLS:
        if col in df.columns:
            df[col] = df[col].replace(0.0, np.nan)

    return df, raw_lines[:header_row]

def extract_params_from_content(df: pd.DataFrame, metadata_lines: list[str]) -> tuple[float|None, float|None]:
    """
    Determines U_1 (filament voltage) and U_3 (retarding voltage)
    from file content rather than filename.
    1. Checks recorded voltage columns (U_A1 -> U_1, U_B1 -> U_3) using rounded median.
    2. Falls back to scanning CASSY header metadata lines if columns are empty.
    """
    u1_val, u3_val = None, None

    if "Voltage U_A1 / V" in df.columns and df["Voltage U_A1 / V"].notna().any():
        u1_val = round(float(df["Voltage U_A1 / V"].dropna().median()), 2)

    if "Voltage U_B1 / V" in df.columns and df["Voltage U_B1 / V"].notna().any():
        u3_val = round(float(df["Voltage U_B1 / V"].dropna().median()), 2)

    # Fallback: parse metadata header rows if sensor columns were all null
    if u1_val is None or u3_val is None:
        header_blob = " ".join(metadata_lines)
        m_u1 = re.search(r"U[_\s]?1\s*[:=]\s*(\d+(?:[.,]\d+)?)", header_blob, re.IGNORECASE)
        m_u3 = re.search(r"U[_\s]?3\s*[:=]\s*(\d+(?:[.,]\d+)?)", header_blob, re.IGNORECASE)
        if u1_val is None and m_u1:
            u1_val = round(float(m_u1.group(1).replace(",", ".")), 2)
        if u3_val is None and m_u3:
            u3_val = round(float(m_u3.group(1).replace(",", ".")), 2)

    return u1_val, u3_val

def discover_and_import_files(folder_path: Path, required_cols: list[str]) -> list[dict]:
    """
    Scans all CSVs, reads content, replaces 0 with null,
    extracts U_1/U_3 from content, and saves cleaned datasets locally.
    """
    if not folder_path.exists() or not folder_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder_path}")

    all_csvs = sorted(folder_path.glob("*.csv"))
    if not all_csvs:
        raise ValueError("No CSV files found in the directory.")

    output_folder.mkdir(parents=True, exist_ok=True)

    records = []
    for file_path in all_csvs:
        try:
            df, meta_lines = read_lab_csv(file_path, required_cols)
        except Exception as e:
            print(f"[WARNING] Skipping {file_path.name} (read error: {e})")
            continue

        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"[WARNING] Skipping {file_path.name} (missing columns: {missing_cols})")
            continue

        u1, u3 = extract_params_from_content(df, meta_lines)
        if u1 is None or u3 is None:
            print(f"[WARNING] Skipping {file_path.name} (could not detect U_1/U_3 in file content)")
            continue

        records.append({
            "path": file_path,
            "name": file_path.name,
            "U_1": u1,
            "U_3": u3,
            "df": df
        })

    records.sort(key=lambda r: (r["U_1"], r["U_3"], r["name"]))
    print(f"[SUCCESS] Imported {len(records)}/{len(all_csvs)} valid CSV files.\n")
    return records

def safe_save_csv(df: pd.DataFrame, path: Path) -> bool:
    temp_path = path.with_suffix(".tmp")
    try:
        df.to_csv(temp_path, index=False)
        if temp_path.exists() and temp_path.stat().st_size > 0:
            temp_path.replace(path)  # Atomic rename on most systems
            return True
        print(f"[WARNING] Export verification failed (empty file): {path.name}")
        return False
    except PermissionError:
        print(f"[ERROR] Cannot write '{path.name}'. Close it if open in Excel and try again.")
        return False
    except OSError as e:
        print(f"[ERROR] Failed to save '{path.name}': {e}")
        return False
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
