import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from config import (
    DOMAIN_U_MAX,
    DOMAIN_U_MIN,
    GAUSSIAN_WINDOW_V,
    MIN_PEAK_DISTANCE_V,
    X_COL,
    Y_COL,
)


def slice_by_domain(
    df: pd.DataFrame, u_min: float = DOMAIN_U_MIN, u_max: float = DOMAIN_U_MAX
) -> tuple[np.ndarray, np.ndarray]:
    """Filters valid (U_B, I_A) rows in [u_min, u_max] and averages duplicate U_B values."""
    valid_df = df.dropna(subset=[X_COL, Y_COL])
    mask = (valid_df[X_COL] >= u_min) & (valid_df[X_COL] <= u_max)
    # Grouping duplicate U_B guarantees strictly increasing x for finite_difference
    sliced_df = (
        valid_df.loc[mask, [X_COL, Y_COL]]
        .groupby(X_COL, as_index=False)[Y_COL]
        .mean()
        .sort_values(by=X_COL)
        .reset_index(drop=True)
    )
    return sliced_df[X_COL].to_numpy(), sliced_df[Y_COL].to_numpy()


def finite_difference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    dydx = np.zeros_like(y, dtype=float)
    dydx[0] = (y[1] - y[0]) / (x[1] - x[0])
    dydx[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    dydx[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    return dydx


def gradient_ascent_peak(
    x: np.ndarray,
    y: np.ndarray,
    start_x: float,
    lr: float = 0.02,
    tol: float = 1e-5,
    max_iter: int = 500,
) -> tuple[float, float]:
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


def fit_peaks_gaussian(
    x: np.ndarray,
    y: np.ndarray,
    peak_xs: list[float],
    peak_ys: list[float],
    window_v: float = GAUSSIAN_WINDOW_V,
) -> list[tuple[np.ndarray, np.ndarray, list[float]]]:
    """Fits a Gaussian curve around each detected local maximum."""
    fits = []
    for px, py in zip(peak_xs, peak_ys):
        window_mask = (x >= px - window_v) & (x <= px + window_v)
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


def detect_all_peaks(
    x: np.ndarray, y: np.ndarray, min_distance_v: float = MIN_PEAK_DISTANCE_V
) -> tuple[list[float], list[float], list[float], float]:
    """
    Finds local maxima separated by >= min_distance_v, refines each with gradient
    ascent, and computes peak-to-peak distances (Delta U).
    """
    avg_dx = np.mean(np.diff(x)) if len(x) > 1 else 0.1
    min_dist_samples = max(1, int(min_distance_v / avg_dx))

    raw_indices, _ = find_peaks(
        y, distance=min_dist_samples, prominence=0.05 * (np.max(y) - np.min(y))
    )

    refined_peaks = [gradient_ascent_peak(x, y, start_x=x[idx]) for idx in raw_indices]

    if not refined_peaks and len(x) > 0:
        idx = int(np.argmax(y))
        refined_peaks.append(gradient_ascent_peak(x, y, start_x=x[idx]))

    refined_peaks.sort(key=lambda p: p[0])
    peak_xs = [p[0] for p in refined_peaks]
    peak_ys = [p[1] for p in refined_peaks]

    delta_u = list(np.diff(peak_xs)) if len(peak_xs) >= 2 else []
    mean_delta_u = float(np.mean(delta_u)) if delta_u else np.nan
    return peak_xs, peak_ys, delta_u, mean_delta_u


def analyze_record(
    rec: dict,
    tasks: list[str],
    u_min: float = DOMAIN_U_MIN,
    u_max: float = DOMAIN_U_MAX,
) -> tuple[dict, dict] | None:
    """Runs domain slicing, peak detection, and optional Gaussian fitting for one file."""
    fname = rec["name"]
    df = rec["df"]
    u1, u3 = rec["U_1"], rec["U_3"]

    x, y = slice_by_domain(df, u_min=u_min, u_max=u_max)
    if len(x) < 3:
        print(
            f"[WARNING] Skipping {fname}: insufficient valid points in "
            f"{u_min:g}–{u_max:g} V range ({len(x)} found)."
        )
        return None

    peak_xs, peak_ys, delta_u, mean_delta_u = detect_all_peaks(x, y)
    gaussian_fits = (
        fit_peaks_gaussian(x, y, peak_xs, peak_ys) if "regression" in tasks else []
    )

    result = {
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
    summary_row = {
        "File": fname,
        "U_1 (V)": u1,
        "U_3 (V)": u3,
        "Peak Voltages (V)": "; ".join(f"{px:.3f}" for px in peak_xs),
        "Peak Currents (nA)": "; ".join(f"{py:.3f}" for py in peak_ys),
        "Delta U (V)": "; ".join(f"{d:.3f}" for d in delta_u),
        "Mean Delta U (V)": round(mean_delta_u, 4) if not np.isnan(mean_delta_u) else np.nan,
    }
    return result, summary_row


def analyze_records(
    selected_records: list[dict],
    tasks: list[str],
    u_min: float = DOMAIN_U_MIN,
    u_max: float = DOMAIN_U_MAX,
) -> tuple[list[dict], list[dict]]:
    """Processes all selected file records and collects results + summary rows."""
    processed_results = []
    summary_rows = []
    for rec in selected_records:
        outcome = analyze_record(rec, tasks, u_min=u_min, u_max=u_max)
        if outcome is None:
            continue
        res, row = outcome
        processed_results.append(res)
        summary_rows.append(row)
    return processed_results, summary_rows
