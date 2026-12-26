import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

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