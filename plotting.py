from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline

from config import FILTERED_Y_COLUMN, X_COLUMN, Y_COLUMN


def plot_raw_data(sample_name: str, df_sample: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    plt.scatter(df_sample[X_COLUMN], df_sample[Y_COLUMN], s=15, color="tab:blue", alpha=0.7, label="Raw Discrete Data")
    plt.title(f"Franck-Hertz Curve ({sample_name})")
    plt.xlabel("Acceleration Voltage $U_B$ (V)")
    plt.ylabel("Collector Current $I_A$ (nA)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()


def compute_continuous_curve(df_sample: pd.DataFrame, num_points: int = 500):
    df_sorted = df_sample.sort_values(by=X_COLUMN).drop_duplicates(subset=X_COLUMN)
    x = df_sorted[X_COLUMN].to_numpy()
    y_col = FILTERED_Y_COLUMN if FILTERED_Y_COLUMN in df_sorted.columns else Y_COLUMN
    y = df_sorted[y_col].to_numpy()

    if len(x) < 4:
        return x, y, None, None

    x_dense = np.linspace(x.min(), x.max(), num_points)
    y_continuous = make_interp_spline(x, y, k=3)(x_dense)
    return x, y, x_dense, y_continuous


def graph_individual(sample_name: str, df_sample: pd.DataFrame, continuous_dir: Path, png_dir: Path, close_fig: bool = True):
    x, y, x_dense, y_continuous = compute_continuous_curve(df_sample)
    if x_dense is None:
        print(f"Not enough unique points in {sample_name} for cubic spline interpolation.")
        return

    pd.DataFrame({
        X_COLUMN: x_dense,
        "Smoothed Collector current I_A / nA": y_continuous,
    }).to_csv(continuous_dir / f"{sample_name}_continuous.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, s=12, color="gray", alpha=0.4, label="Data")
    plt.plot(x_dense, y_continuous, color="crimson", linewidth=2, label="Continuous")
    plt.title(f"Franck-Hertz Curve ({sample_name})")
    plt.xlabel("Acceleration Voltage $U_B$ (V)")
    plt.ylabel("Collector Current $I_A$ (nA)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_dir / f"{sample_name}_plot.png", dpi=300, bbox_inches="tight")
    if close_fig:
        plt.close()


def graph_grouped(group_name: str, trials: dict, continuous_dir: Path, png_dir: Path, close_fig: bool = True):
    plt.figure(figsize=(9, 5.5))
    x_mins, x_maxs, trial_curves = [], [], []

    for trial_name, df_trial in trials.items():
        x, y, x_dense, y_continuous = compute_continuous_curve(df_trial)
        if x_dense is None:
            continue
        x_mins.append(x.min())
        x_maxs.append(x.max())
        trial_curves.append((trial_name, x, y, x_dense, y_continuous))

    if not trial_curves:
        print(f"Skipping group {group_name}: insufficient data.")
        plt.close()
        return

    common_min, common_max = max(x_mins), min(x_maxs)
    if common_min >= common_max:
        print(f"Skipping group {group_name}: no overlapping voltage range.")
        plt.close()
        return

    common_x = np.linspace(common_min, common_max, 500)
    interpolated_ys = []

    for trial_name, x, y, x_dense, y_continuous in trial_curves:
        short_label = trial_name.replace(group_name, "").strip(" _") or trial_name
        plt.scatter(x, y, s=8, alpha=0.25)
        plt.plot(x_dense, y_continuous, linewidth=1.2, alpha=0.75, label=f"{short_label} (Continuous)")
        interpolated_ys.append(np.interp(common_x, x_dense, y_continuous))

    y_mean = np.mean(interpolated_ys, axis=0)
    y_std = np.std(interpolated_ys, axis=0)

    plt.plot(common_x, y_mean, color="black", linewidth=2.2, linestyle="--", label="Group Mean")
    plt.fill_between(common_x, y_mean - y_std, y_mean + y_std, color="gray", alpha=0.2, label="±1 SD")

    pd.DataFrame({
        X_COLUMN: common_x,
        "Mean Collector current I_A / nA": y_mean,
        "Std Collector current I_A / nA": y_std,
    }).to_csv(continuous_dir / f"{group_name}_grouped_continuous.csv", index=False)

    plt.title(f"Franck-Hertz Curve — Grouped ({group_name})")
    plt.xlabel("Acceleration Voltage $U_B$ (V)")
    plt.ylabel("Collector Current $I_A$ (nA)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_dir / f"{group_name}_grouped_plot.png", dpi=300, bbox_inches="tight")
    if close_fig:
        plt.close()


def show_plots():
    plt.show()
