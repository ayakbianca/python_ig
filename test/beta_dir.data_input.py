import re
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.interpolate import make_interp_spline

# Folder path
# folder = Path(r"C:\Users\bened\Institut Teknologi Bandung\Haykal Naefta Fatiha - Metode Komputasi\Raw Data Modul 04\Raw Data CSV")
folder = Path(r"beta_dir/Raw Data CSV")

# Required columns in CSV data
Required_Columns = [
    "Time t / s",
    "Voltage U_A1 / V",
    "Voltage U_B1 / V",
    "Collector current I_A / nA",
    "Acceleration voltage U_B / V"
]

# File detection in folder
csv_files = list(folder.glob("*.csv"))
for file in csv_files:
    print(file.name)
print(f"Total .csv files: {len(csv_files)}")

# Import data and save data in dataset
datasets = {}
for file in sorted(folder.glob("*.csv")):
    df = pd.read_csv(file, sep=";", decimal=",", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    missing = [col for col in Required_Columns if col not in df.columns]
    if missing:
        print(f"Skipping {file.name} - Missing columns: {missing}")
        continue

    df = df[Required_Columns].copy()
    for col in Required_Columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)
    datasets[file.stem] = df
    print(f"Cleaned & imported: {file.name} ({len(df)} valid rows)")

def plot_raw_data(sample_name: str, df_sample: pd.DataFrame):
    x_raw = df_sample["Acceleration voltage U_B / V"]
    y_raw = df_sample["Collector current I_A / nA"]

    plt.figure(figsize=(8, 5))
    plt.scatter(x_raw, y_raw, s=15, color="tab:blue", alpha=0.7, label="Raw Discrete Data")
    plt.title(f"Franck-Hertz Curve ({sample_name})")
    plt.xlabel("Acceleration Voltage $U_B$ (V)")
    plt.ylabel("Collector Current $I_A$ (nA)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Compute continuous spline curve for a single DataFrame
def compute_continuous_curve(df_sample: pd.DataFrame, num_points: int = 500):
    df_sorted = df_sample.sort_values(by="Acceleration voltage U_B / V").drop_duplicates(
        subset="Acceleration voltage U_B / V"
    )
    x = df_sorted["Acceleration voltage U_B / V"].to_numpy()
    y = df_sorted["Collector current I_A / nA"].to_numpy()

    if len(x) < 4:
        return x, y, None, None

    window = min(15, len(y) if len(y) % 2 == 1 else len(y) - 1)
    y_smooth = savgol_filter(y, window_length=window, polyorder=min(3, window - 1))

    x_dense = np.linspace(x.min(), x.max(), num_points)
    y_continuous = make_interp_spline(x, y_smooth, k=3)(x_dense)
    return x, y, x_dense, y_continuous

def graph_individual(sample_name: str, df_sample: pd.DataFrame, continuous_dir: Path, png_dir: Path):
    x, y, x_dense, y_continuous = compute_continuous_curve(df_sample)
    if x_dense is None:
        print(f"Not enough unique points in {sample_name} for cubic spline interpolation.")
        return

    pd.DataFrame({
        "Acceleration voltage U_B / V": x_dense,
        "Smoothed Collector current I_A / nA": y_continuous
    }).to_csv(continuous_dir / f"{sample_name}_continuous.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, s=12, color="gray", alpha=0.4, label="Raw")
    plt.plot(x_dense, y_continuous, color="crimson", linewidth=2, label="Continuous")
    plt.title(f"Franck-Hertz Curve ({sample_name})")
    plt.xlabel("Acceleration Voltage $U_B$ (V)")
    plt.ylabel("Collector Current $I_A$ (nA)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_dir / f"{sample_name}_plot.png", dpi=300, bbox_inches="tight")

def graph_grouped(group_name: str, trials: dict, continuous_dir: Path, png_dir: Path):
    plt.figure(figsize=(9, 5.5))
    # Determine overlapping voltage range across all trials in this group
    x_mins, x_maxs = [], []
    trial_curves = []

    for trial_name, df_trial in trials.items():
        x, y, x_dense, y_continuous = compute_continuous_curve(df_trial)
        if x_dense is None:
            continue
        x_mins.append(x.min())
        x_maxs.append(x.max())
        trial_curves.append((trial_name, x, y, x_dense, y_continuous))
    if not trial_curves:
        print(f"Skipping group {group_name}: insufficient data.")
        return
    
    # Common grid for averaging across DATA1, DATA2, DATA3
    common_x = np.linspace(max(x_mins), min(x_maxs), 500)
    interpolated_ys = []

    for trial_name, x, y, x_dense, y_continuous in trial_curves:
        # Extract short label (e.g., "DATA1")
        short_label = trial_name.replace(f"{group_name}_", "")
        plt.scatter(x, y, s=8, alpha=0.25)
        plt.plot(x_dense, y_continuous, linewidth=1.2, alpha=0.75, label=f"{short_label} (Continuous)")

        # Resample onto common_x to compute the group mean curve
        y_on_common = np.interp(common_x, x_dense, y_continuous)
        interpolated_ys.append(y_on_common)

    # Calculate mean and standard deviation across trials
    y_mean = np.mean(interpolated_ys, axis=0)
    y_std = np.std(interpolated_ys, axis=0)

    plt.plot(common_x, y_mean, color="black", linewidth=2.2, linestyle="--", label="Group Mean")
    plt.fill_between(common_x, y_mean - y_std, y_mean + y_std, color="gray", alpha=0.2, label="±1 SD")

    # Save averaged continuous curve CSV
    pd.DataFrame({
        "Acceleration voltage U_B / V": common_x,
        "Mean Collector current I_A / nA": y_mean,
        "Std Collector current I_A / nA": y_std
    }).to_csv(continuous_dir / f"{group_name}_grouped_continuous.csv", index=False)

    plt.title(f"Franck-Hertz Curve — Grouped ({group_name})")
    plt.xlabel("Acceleration Voltage $U_B$ (V)")
    plt.ylabel("Collector Current $I_A$ (nA)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_dir / f"{group_name}_grouped_plot.png", dpi=300, bbox_inches="tight")

if __name__ == "__main__":
    if not datasets:
        print("No datasets available to process.")
    else:
        choice = input("\nChoose processing mode, [1] Individual or [2] Grouped by parameters (1/2): ").strip()

        if choice == "2":
            base_output = folder.parent / "Processed_Output" / "Grouped (5 subgroups)"
            cleaned_folder = base_output / "cleaned"
            continuous_folder = base_output / "continuous"
            png_folder = base_output / "png"

            for sub in (cleaned_folder, continuous_folder, png_folder):
                sub.mkdir(parents=True, exist_ok=True)

            # Group datasets by parameter prefix (removes _DATA1, _DATA2, _DATA3, etc.)
            grouped_datasets = defaultdict(dict)
            for sample_name, df in datasets.items():
                group_key = re.sub(r"_DATA\d+$", "", sample_name, flags=re.IGNORECASE)
                grouped_datasets[group_key][sample_name] = df

            print(f"\nFound {len(grouped_datasets)} parameter groups:")
            for group_name, trials in grouped_datasets.items():
                print(f"  - {group_name}: {list(trials.keys())}")

                # Combine cleaned DataFrames into one CSV with a 'Trial' column
                combined_list = []
                for trial_name, df_trial in trials.items():
                    df_copy = df_trial.copy()
                    df_copy.insert(0, "Trial", trial_name)
                    combined_list.append(df_copy)

                df_grouped_cleaned = pd.concat(combined_list, ignore_index=True)
                df_grouped_cleaned.to_csv(cleaned_folder / f"{group_name}_grouped_cleaned.csv", index=False)

                # Generate 1 combined graph per group (5 images total)
                graph_grouped(group_name, trials, continuous_folder, png_folder)

        else:
            base_output = folder.parent / "Processed_Output" / "Individual"
            cleaned_folder = base_output / "cleaned"
            continuous_folder = base_output / "continuous"
            png_folder = base_output / "png"

            for sub in (cleaned_folder, continuous_folder, png_folder):
                sub.mkdir(parents=True, exist_ok=True)
            for sample_name, df in datasets.items():
                df.to_csv(cleaned_folder / f"{sample_name}_cleaned.csv", index=False)
                graph_individual(sample_name, df, continuous_folder, png_folder)
        plt.show()