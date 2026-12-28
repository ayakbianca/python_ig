from pathlib import Path
import numpy as np
import pandas as pd

# Raw Data location
main_folder = Path(r"C:\Users\bened\Institut Teknologi Bandung\Haykal Naefta Fatiha - Metode Komputasi\Raw Data Modul 04\Raw Data CSV")

def moving_average(y, window=5):
    # Optional smoothing to suppress 1-2 sample jitter before peak finding.
    if window <= 1:
        return list(y)
    half = window // 2
    n = len(y)
    smoothed = []
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        smoothed.append(sum(y[start:end]) / (end - start))
    return smoothed

def find_true_peaks(y, prominence=0.05, min_distance=15, smooth_window=1):
    """
    1. Finds all local maxima (including flat plateaus).
    2. Filters out noise peaks using topographic prominence.
    3. Keeps only the tallest peak within any min_distance window.
    """
    data = moving_average(y, smooth_window) if smooth_window > 1 else list(y)
    n = len(data)
    if n < 3:
        return []

    # 1. Local maxima (handles flat plateaus)
    local_peaks = []
    i = 1
    while i < n - 1:
        if data[i] > data[i - 1]:
            start = i
            while i < n - 1 and data[i] == data[i + 1]:
                i += 1
            if i < n - 1 and data[i] > data[i + 1]:
                # Pick midpoint of the plateau
                local_peaks.append((start + i) // 2)
        i += 1

    # 2. Prominence filtering
    prominent_peaks = []
    for p in local_peaks:
        peak_val = data[p]

        # Walk left until a strictly higher point or start of array
        left_min = peak_val
        l = p - 1
        while l >= 0 and data[l] <= peak_val:
            if data[l] < left_min:
                left_min = data[l]
            l -= 1

        # Walk right until a strictly higher point or end of array
        right_min = peak_val
        r = p + 1
        while r < n and data[r] <= peak_val:
            if data[r] < right_min:
                right_min = data[r]
            r += 1

        # Reference contour is the higher of the two valleys
        contour_level = max(left_min, right_min)
        peak_prominence = peak_val - contour_level
        if peak_prominence >= prominence:
            prominent_peaks.append(p)

    # 3. Distance filtering (tallest peak wins)
    sorted_by_height = sorted(prominent_peaks, key=lambda idx: data[idx], reverse=True)
    kept_peaks = []
    for candidate in sorted_by_height:
        if all(abs(candidate - kept) >= min_distance for kept in kept_peaks):
            kept_peaks.append(candidate)

    # Return indices sorted left-to-right (increasing U_B)
    return sorted(kept_peaks)

def get_peak_distances(file_path, prominence=0.05, min_sample_distance=15):
    df = pd.read_csv(file_path, sep=";", decimal=",", encoding="utf-8-sig").iloc[1:].copy()

    x = df["Acceleration voltage U_B / V"].values
    y = df["Collector current I_A / nA"].values

    # Trim the rising discharge/saturation tail above 62 V when present
    max_y_end = np.max(y[x > 65]) if np.any(x > 65) else 0
    max_y_mid = np.max(y[(x > 10) & (x <= 62)])
    if max_y_end > max_y_mid * 1.15:
        valid_mask = (y > 0.05) & (x <= 62.0)
    else:
        valid_mask = (y > 0.05) & (x < np.max(x) - 0.5)

    x_clean = x[valid_mask]
    y_clean = y[valid_mask]

    # Sort by acceleration voltage U_B
    sort_idx = np.argsort(x_clean)
    x_clean = x_clean[sort_idx]
    y_clean = y_clean[sort_idx]

    # Detect peaks
    peaks = find_true_peaks(
    y_clean,
    prominence=prominence,
    min_distance=min_sample_distance,
    smooth_window=1,  # If the raw current I_A has high-frequency noise, try 3 or 5
    )
    peak_x = x_clean[peaks]

    # Consecutive distances between peaks (Delta U_B)
    distances = np.diff(peak_x)

    # Summary statistics
    mean_dist = np.mean(distances) if len(distances) > 0 else np.nan
    std_dist = np.std(distances, ddof=1) if len(distances) > 1 else 0.0

    # Linear regression slope method: U_B(n) = slope * n + offset
    slope = np.nan
    if len(peak_x) >= 2:
        n = np.arange(1, len(peak_x) + 1)
        slope, _ = np.polyfit(n, peak_x, 1)

    # Build row with each item in its own column
    row = {
        "file": file_path.name,
        "num_peaks": len(peak_x),
        "mean_distance_V": round(float(mean_dist), 3) if not np.isnan(mean_dist) else np.nan,
        "std_distance_V": round(float(std_dist), 3),
        "linear_slope_V": round(float(slope), 3) if not np.isnan(slope) else np.nan,
    }

    for i, px in enumerate(peak_x):
        row[f"peak_{i+1}_V"] = round(float(px), 3)

    for i, d in enumerate(distances):
        row[f"distance_{i+1}_{i+2}_V"] = round(float(d), 3)

    return row

# Process all 15 CSV files in the folder
csv_files = sorted(main_folder.glob("*.csv"))
print(f"Found {len(csv_files)} CSV files.")

rows = [get_peak_distances(f) for f in csv_files]
summary_df = pd.DataFrame(rows)

# rder columns neatly
base_cols = ["file", "num_peaks"]
peak_cols = sorted([c for c in summary_df.columns if c.startswith("peak_")])
dist_cols = sorted([c for c in summary_df.columns if c.startswith("distance_")])
stat_cols = ["mean_distance_V", "std_distance_V", "linear_slope_V"]

summary_df = summary_df[base_cols + peak_cols + dist_cols + stat_cols]
print(summary_df.to_string(index=False))