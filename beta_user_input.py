import re
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import questionary
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

# Documents
"""
Questionary - https://questionary.readthedocs.io/en/stable/
"""

#Location of data
main_folder = Path(r"C:\Users\bened\Institut Teknologi Bandung\Haykal Naefta Fatiha - Metode Komputasi\Raw Data Modul 04\Raw Data CSV")

# Location of saved data (after processed)
output_folder = main_folder / "Processed_Dataset"

# Required columns in CSV data (Mandatory)
REQUIRED_COLUMNS = [
    "Time t / s",
    "Voltage U_A1 / V",
    "Voltage U_B1 / V",
    "Collector current I_A / nA",
    "Acceleration voltage U_B / V"
]

# Columns where 0 represents missing/unrecorded sensor data (exclude Time t = 0)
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

# User Input
def get_user_selections(file_records: list[dict]) -> tuple[list[dict], list[str], str]:
    """
    Interactive terminal checklists for choosing files freely,
    selecting analysis outputs, and choosing plot layout.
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
                choices=[questionary.Choice(f"U_1 = {v} V", value=v, checked=True) for v in available_u1],
                validate=lambda sel: True if len(sel) > 0 else "Select at least one U_1 value (use Spacebar)."
            ).ask()
            if chosen_u1 is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

            u1_filtered = [r for r in file_records if r["U_1"] in chosen_u1]
            available_u3 = sorted({r["U_3"] for r in u1_filtered})

            chosen_u3 = questionary.checkbox(
                "Select U_3 values:",
                choices=[questionary.Choice(f"U_3 = {v} V", value=v, checked=True) for v in available_u3],
                validate=lambda sel: True if len(sel) > 0 else "Select at least one U_3 value (use Spacebar)."
            ).ask()
            if chosen_u3 is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

            candidate_records = [r for r in u1_filtered if r["U_3"] in chosen_u3]

        # File Checklist: blocks Enter if 0 files are toggled
        file_choices = [
            questionary.Choice(
                title=f"{r['name']}  [Content: U_1={r['U_1']} V, U_3={r['U_3']} V]",
                value=r
            )
            for r in candidate_records
        ]

        selected_records = questionary.checkbox(
            "Select CSV files to process (Space = toggle, a = all, i = invert, Enter = confirm):",
            choices=file_choices,
            validate=lambda sel: True if len(sel) > 0 else "No files selected! Press Spacebar to select at least one file before pressing Enter."
        ).ask()

        if selected_records is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        # Analysis Tasks Checklist: blocks Enter if 0 tasks are toggled
        tasks = questionary.checkbox(
            "Select processing & output tasks:",
            choices=[
                questionary.Choice("Graph (Plot curves)", value="graph", checked=True),
                questionary.Choice("Regression (Gaussian peak fit)", value="regression", checked=True),
                questionary.Choice("Maximum point (Local peaks)", value="maximum_point", checked=True),
                questionary.Choice("Distance between peaks (Delta U)", value="peak_distance", checked=True),
            ],
            validate=lambda sel: True if len(sel) > 0 else "Select at least one processing task (use Spacebar)."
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
                    questionary.Choice("Group curves by U_3", value="3"),
                ]
            ).ask()
            if plot_choice is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

        # Review confirmation with choices
        print("\n" + "=" * 50)
        print("REVIEW YOUR SELECTION")
        print("=" * 50)
        print(f"Files ({len(selected_records)} selected):")
        for r in selected_records:
            print(f"  - {r['name']} (U_1={r['U_1']} V, U_3={r['U_3']} V)")
        print(f"Tasks : {', '.join(tasks)}")
        if "graph" in tasks:
            plot_labels = {"1": "Individual", "2": "Group by U_1", "3": "Group by U_3"}
            print(f"Plot  : {plot_labels[plot_choice]}")
        print("=" * 50 + "\n")

        action = questionary.select(
            "Proceed to data processing with these settings?",
            choices=[
                questionary.Choice("Yes, proceed to data processing", value="proceed"),
                questionary.Choice("No, re-select files and options", value="recheck"),
            ]
        ).ask()

        if action is None:
            raise KeyboardInterrupt("Selection cancelled by user.")
        if action == "proceed":
            return selected_records, tasks, plot_choice

# Slicing and segmentation by Acceleration Voltage domain.
def slice_by_domain(df: pd.DataFrame, u_min: float = 10.0, u_max: float = 55.0):
    valid_df = df.dropna(subset=["Acceleration voltage U_B / V", "Collector current I_A / nA"])
    mask = (valid_df["Acceleration voltage U_B / V"] >= u_min) & (valid_df["Acceleration voltage U_B / V"] <= u_max)
    sliced_df = valid_df[mask].sort_values(by="Acceleration voltage U_B / V").reset_index(drop=True)
    x = sliced_df["Acceleration voltage U_B / V"].to_numpy()
    y = sliced_df["Collector current I_A / nA"].to_numpy()
    return x, y

def finite_difference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dydx = np.zeros_like(y, dtype=float)
    dydx[0] = (y[1] - y[0]) / (x[1] - x[0])
    dydx[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    dydx[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    return dydx

def gradient_ascent_peak(x: np.ndarray, y: np.ndarray, start_x: float, lr: float = 0.02, tol: float = 1e-5, max_iter: int = 500):
    curr_x = start_x
    dydx = finite_difference(x, y)
    for _ in range(max_iter):
        grad = np.interp(curr_x, x, dydx)
        next_x = np.clip(curr_x + lr * grad, x.min(), x.max())
        if abs(next_x - curr_x) < tol:
            curr_x = next_x
            break
        curr_x = next_x
    return float(curr_x), float(np.interp(curr_x, x, y))

def gaussian_model(x, a, x0, sigma, offset):
    return a * np.exp(-((x - x0) ** 2) / (2 * sigma ** 2)) + offset

def fit_peaks_gaussian(x: np.ndarray, y: np.ndarray, peak_xs: list[float], peak_ys: list[float]):
    """Fits a Gaussian curve around each detected local maximum."""
    fits = []
    for px, py in zip(peak_xs, peak_ys):
        window_mask = (x >= px - 2.5) & (x <= px + 2.5)
        x_win, y_win = x[window_mask], y[window_mask]
        if len(x_win) < 5:
            continue
        p0 = [max(py - np.min(y_win), 0.1), px, 1.2, np.min(y_win)]
        try:
            popt, _ = curve_fit(gaussian_model, x_win, y_win, p0=p0, maxfev=5000)
            y_fit = gaussian_model(x_win, *popt)
        except RuntimeError:
            popt = p0
            y_fit = y_win
        fits.append((x_win, y_fit, popt))
    return fits


def detect_all_peaks(x: np.ndarray, y: np.ndarray):
    """
    Finds all local maxima in the Franck-Hertz curve (separated by >= 10 V),
    refines each with gradient ascent, and computes peak-to-peak distances (Delta U).
    """
    # Estimate sample spacing in Volts to enforce minimum ~10V distance between Neon peaks
    avg_dx = np.mean(np.diff(x)) if len(x) > 1 else 0.1
    min_dist_samples = max(1, int(10.0 / avg_dx))

    raw_indices, _ = find_peaks(y, distance=min_dist_samples, prominence=0.05 * (np.max(y) - np.min(y)))

    refined_peaks = []
    for idx in raw_indices:
        px, py = gradient_ascent_peak(x, y, start_x=x[idx])
        refined_peaks.append((px, py))

    # Fallback if curve is too noisy/flat for prominence filter
    if not refined_peaks and len(x) > 0:
        idx = int(np.argmax(y))
        refined_peaks.append(gradient_ascent_peak(x, y, start_x=x[idx]))

    refined_peaks.sort(key=lambda p: p[0])
    peak_xs = [p[0] for p in refined_peaks]
    peak_ys = [p[1] for p in refined_peaks]

    delta_u = list(np.diff(peak_xs)) if len(peak_xs) >= 2 else []
    mean_delta_u = float(np.mean(delta_u)) if delta_u else np.nan

    return peak_xs, peak_ys, delta_u, mean_delta_u

def main():
    # Import files, check parameters from content, convert 0 -> null, save locally
    file_records = discover_and_import_files(main_folder, REQUIRED_COLUMNS)

    # Interactive checklist selection
    selected_records, tasks, plot_choice = get_user_selections(file_records)

    processed_results = []
    summary_rows = []

    # Process selected files
    for idx, rec in enumerate(selected_records, start=1):
        fname = rec["name"]
        df = rec["df"]
        u1, u3 = rec["U_1"], rec["U_3"]

        x, y = slice_by_domain(df, u_min=10.0, u_max=55.0)

        """
        if a file has fewer than 3 valid data points in that voltage range, 
        the loop immediately skips the rest of the math 
        (detect_all_peaks, fit_peaks_gaussian, and adding it to summary_rows) 
        and moves straight to the next file.
        """
        if len(x) < 3:
            print(f"[WARNING] Skipping {fname}: insufficient valid points in 10–55 V range ({len(x)} found).")
            continue

        peak_xs, peak_ys, delta_u, mean_delta_u = detect_all_peaks(x, y)
        gaussian_fits = fit_peaks_gaussian(x, y, peak_xs, peak_ys) if "regression" in tasks else []

        res = {
            "file": fname,
            "U_1": u1,
            "U_3": u3,
            "df": df,
            "x": x,
            "y": y,
            "peak_xs": peak_xs,
            "peak_ys": peak_ys,
            "delta_u": delta_u,
            "mean_delta_u": mean_delta_u,
            "gaussian_fits": gaussian_fits,
        }
        processed_results.append(res)

        print(f"\n[{idx}/{len(selected_records)}] {fname} (U_1={u1} V, U_3={u3} V)")
        if "maximum_point" in tasks:
            peaks_str = ", ".join([f"({px:.2f} V, {py:.2f} nA)" for px, py in zip(peak_xs, peak_ys)])
            print(f"   Maximum Points : {peaks_str}")
        if "peak_distance" in tasks:
            du_str = ", ".join([f"{d:.2f} V" for d in delta_u]) if delta_u else "N/A (< 2 peaks)"
            print(f"   Delta U        : [{du_str}]  |  Mean Delta U = {mean_delta_u:.2f} V")
        if "regression" in tasks:
            centers = ", ".join([f"{popt[1]:.2f} V" for _, _, popt in gaussian_fits])
            print(f"   Gaussian Fit x0: [{centers}]")

        summary_rows.append({
            "File": fname,
            "U_1 (V)": u1,
            "U_3 (V)": u3,
            "Peak Voltages (V)": "; ".join(f"{px:.3f}" for px in peak_xs),
            "Peak Currents (nA)": "; ".join(f"{py:.3f}" for py in peak_ys),
            "Delta U (V)": "; ".join(f"{d:.3f}" for d in delta_u),
            "Mean Delta U (V)": round(mean_delta_u, 4) if not np.isnan(mean_delta_u) else np.nan
        })

    # Plotting ("graph" task)
    if "graph" in tasks:
        if plot_choice == "1":
            for res in processed_results:
                plt.figure(figsize=(8, 5))
                plt.plot(res["x"], res["y"], label="Data (0 -> Null)", color="steelblue")

                if "regression" in tasks:
                    for i, (xf, yf, _) in enumerate(res["gaussian_fits"]):
                        plt.plot(xf, yf, "--", color="darkorange", label="Gaussian Fit" if i == 0 else "")

                if "maximum_point" in tasks:
                    plt.scatter(res["peak_xs"], res["peak_ys"], color="red", zorder=5, label="Local Maxima")

                title_du = f" | Mean ΔU={res['mean_delta_u']:.2f} V" if "peak_distance" in tasks and not np.isnan(res["mean_delta_u"]) else ""
                plt.title(f"{res['file']} | U_1={res['U_1']}V, U_3={res['U_3']}V{title_du}")
                plt.xlabel("Acceleration Voltage U_B / V")
                plt.ylabel("Collector Current I_A / nA")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
            plt.show()

        elif plot_choice in ("2", "3"):
            group_key = "U_1" if plot_choice == "2" else "U_3"
            grouped = defaultdict(list)
            for res in processed_results:
                grouped[res[group_key]].append(res)

            for param_val, items in grouped.items():
                plt.figure(figsize=(9, 6))
                for res in items:
                    other_key = "U_3" if group_key == "U_1" else "U_1"
                    du_lbl = f", ΔŪ={res['mean_delta_u']:.2f}V" if "peak_distance" in tasks and not np.isnan(res["mean_delta_u"]) else ""
                    lbl = f"{res['file']} ({other_key}={res[other_key]}V{du_lbl})"
                    plt.plot(res["x"], res["y"], label=lbl)
                    if "maximum_point" in tasks:
                        plt.scatter(res["peak_xs"], res["peak_ys"], s=35)
                plt.title(f"Franck-Hertz Curves Grouped by {group_key} = {param_val} V")
                plt.xlabel("Acceleration Voltage U_B / V")
                plt.ylabel("Collector Current I_A / nA")
                plt.legend(fontsize="small")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
            plt.show()

    # Option to save processed data in {output_folder}
    if summary_rows:
        print("")
        save_choice = questionary.select(
            f"Save cleaned CSVs and analysis summary to '{output_folder}'?",
            choices=[
                questionary.Choice("Yes, save files", value="yes"),
                questionary.Choice("No, skip saving", value="no"),
            ]
        ).ask()

        if save_choice is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        if save_choice == "yes":
            output_folder.mkdir(parents=True, exist_ok=True)

            for res in processed_results:
                save_path = output_folder / f"cleaned_{res['file']}"
                res["df"].to_csv(save_path, index=False)

            summary_df = pd.DataFrame(summary_rows)
            summary_path = output_folder / "analysis_summary.csv"
            summary_df.to_csv(summary_path, index=False)
            print(f"\n[SAVED] Cleaned CSVs and summary exported to: {output_folder}")
        else:
            print("\n[INFO] Skipping file export as requested.")
    else:
        print("\n[WARNING] No files produced valid results to save.")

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

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Operation cancelled by user. Exiting cleanly.")
    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")