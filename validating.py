
import re
from pathlib import Path

import numpy as np
import pandas as pd
import questionary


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


def read_lab_csv(file_path: Path, required_cols: list):
    """
    Reads CASSY Lab CSV exports, extracts metadata,
    normalizes decimals, and converts missing-data zeros to NaN.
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

    for col in ZERO_TO_NULL_COLS:
        if col in df.columns:
            df[col] = df[col].replace(0.0, np.nan)

    return df, raw_lines[:header_row]


def extract_params_from_content(df, metadata_lines):
    """
    Determines U_1 and U_3 from file content.
    Uses metadata as fallback if sensor columns are empty.
    """
    u1_val, u3_val = None, None

    if "Voltage U_A1 / V" in df.columns and df["Voltage U_A1 / V"].notna().any():
        u1_val = round(float(df["Voltage U_A1 / V"].dropna().median()), 2)

    if "Voltage U_B1 / V" in df.columns and df["Voltage U_B1 / V"].notna().any():
        u3_val = round(float(df["Voltage U_B1 / V"].dropna().median()), 2)

    if u1_val is None or u3_val is None:
        header_blob = " ".join(metadata_lines)

        m_u1 = re.search(
            r"U[_\s]?1\s*[:=]\s*(\d+(?:[.,]\d+)?)",
            header_blob,
            re.IGNORECASE
        )

        m_u3 = re.search(
            r"U[_\s]?3\s*[:=]\s*(\d+(?:[.,]\d+)?)",
            header_blob,
            re.IGNORECASE
        )

        if u1_val is None and m_u1:
            u1_val = round(float(m_u1.group(1).replace(",", ".")), 2)

        if u3_val is None and m_u3:
            u3_val = round(float(m_u3.group(1).replace(",", ".")), 2)

    return u1_val, u3_val


def discover_and_import_files(folder_path, required_cols=REQUIRED_COLUMNS):
    """
    Scans CSV files, validates columns and parameters,
    and imports valid datasets.
    """
    if not folder_path.exists() or not folder_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder_path}")

    all_csvs = sorted(folder_path.glob("*.csv"))

    if not all_csvs:
        raise ValueError("No CSV files found in the directory.")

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
            print(f"[WARNING] Skipping {file_path.name} (could not detect U_1/U_3)")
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


def get_user_selections(file_records):
    """
    Interactive terminal checklists for selecting files,
    processing tasks, and plot grouping.
    """
    if not file_records:
        raise ValueError("No valid files available to select.")

    while True:
        filter_mode = questionary.select(
            "How would you like to choose your files?",
            choices=[
                "Pick freely from all detected files (Checklist)",
                "Filter by U_1 and U_3 parameters first, then pick files"
            ]
        ).ask()

        if filter_mode is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        candidate_records = file_records

        if filter_mode.startswith("Filter"):
            available_u1 = sorted({r["U_1"] for r in file_records})

            chosen_u1 = questionary.checkbox(
                "Select U_1 values:",
                choices=[
                    questionary.Choice(f"U_1 = {v} V", value=v, checked=True)
                    for v in available_u1
                ],
                validate=lambda sel: True if len(sel) > 0 else "Select at least one U_1 value."
            ).ask()

            if chosen_u1 is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

            u1_filtered = [
                r for r in file_records if r["U_1"] in chosen_u1
            ]

            available_u3 = sorted({r["U_3"] for r in u1_filtered})

            chosen_u3 = questionary.checkbox(
                "Select U_3 values:",
                choices=[
                    questionary.Choice(f"U_3 = {v} V", value=v, checked=True)
                    for v in available_u3
                ],
                validate=lambda sel: True if len(sel) > 0 else "Select at least one U_3 value."
            ).ask()

            if chosen_u3 is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

            candidate_records = [
                r for r in u1_filtered if r["U_3"] in chosen_u3
            ]

        file_choices = [
            questionary.Choice(
                title=f"{r['name']} [U_1={r['U_1']} V, U_3={r['U_3']} V]",
                value=r
            )
            for r in candidate_records
        ]

        selected_records = questionary.checkbox(
            "Select CSV files to process:",
            choices=file_choices,
            validate=lambda sel: True if len(sel) > 0 else "Select at least one file."
        ).ask()

        if selected_records is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        tasks = questionary.checkbox(
            "Select processing & output tasks:",
            choices=[
                questionary.Choice("Graph (Plot curves)", value="graph", checked=True),
                questionary.Choice("Regression (Gaussian peak fit)", value="regression", checked=True),
                questionary.Choice("Maximum point (Local peaks)", value="maximum_point", checked=True),
                questionary.Choice("Distance between peaks (Delta U)", value="peak_distance", checked=True)
            ],
            validate=lambda sel: True if len(sel) > 0 else "Select at least one task."
        ).ask()

        if tasks is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        plot_choice = "1"

        if "graph" in tasks:
            plot_choice = questionary.select(
                "Select graph grouping mode:",
                choices=[
                    questionary.Choice("Plot each file individually", value="1"),
                    questionary.Choice("Group curves by U_1", value="2"),
                    questionary.Choice("Group curves by U_3", value="3")
                ]
            ).ask()

            if plot_choice is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

        print("\n" + "=" * 50)
        print("REVIEW YOUR SELECTION")
        print("=" * 50)

        print(f"Files ({len(selected_records)} selected):")

        for r in selected_records:
            print(f" - {r['name']} (U_1={r['U_1']} V, U_3={r['U_3']} V)")

        print(f"Tasks: {', '.join(tasks)}")

        if "graph" in tasks:
            labels = {
                "1": "Individual",
                "2": "Group by U_1",
                "3": "Group by U_3"
            }
            print(f"Plot: {labels[plot_choice]}")

        print("=" * 50)

        action = questionary.select(
            "Proceed to data processing?",
            choices=[
                questionary.Choice("Yes, proceed", value="proceed"),
                questionary.Choice("No, re-select", value="recheck")
            ]
        ).ask()

        if action is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        if action == "proceed":
            return selected_records, tasks, plot_choice
