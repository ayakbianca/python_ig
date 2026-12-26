
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from data_processing import (
    finite_difference,
    slice_by_domain
)


def gradient_ascent_peak(
    x,
    y,
    start_x,
    lr=0.02,
    tol=1e-5,
    max_iter=500
):
    curr_x = start_x
    dydx = finite_difference(x, y)

    for _ in range(max_iter):
        grad = np.interp(curr_x, x, dydx)

        next_x = np.clip(
            curr_x + lr * grad,
            x.min(),
            x.max()
        )

        if abs(next_x - curr_x) < tol:
            curr_x = next_x
            break

        curr_x = next_x

    return float(curr_x), float(np.interp(curr_x, x, y))


def gaussian_model(x, a, x0, sigma, offset):
    return (
        a * np.exp(-((x - x0) ** 2) / (2 * sigma ** 2))
        + offset
    )


def fit_peaks_gaussian(x, y, peak_xs, peak_ys):
    """Fits a Gaussian curve around each detected local maximum."""

    fits = []

    for px, py in zip(peak_xs, peak_ys):

        window_mask = (x >= px - 2.5) & (x <= px + 2.5)

        x_win = x[window_mask]
        y_win = y[window_mask]

        if len(x_win) < 5:
            continue

        p0 = [
            max(py - np.min(y_win), 0.1),
            px,
            1.2,
            np.min(y_win)
        ]

        try:
            popt, _ = curve_fit(
                gaussian_model,
                x_win,
                y_win,
                p0=p0,
                maxfev=5000
            )

            y_fit = gaussian_model(x_win, *popt)

        except (RuntimeError, ValueError):
            popt = p0
            y_fit = y_win

        fits.append((x_win, y_fit, popt))

    return fits


def detect_all_peaks(x, y):
    """
    Finds all local maxima, refines their positions,
    and calculates peak-to-peak distances (Delta U).
    """

    if len(x) < 3:
        return [], [], [], np.nan

    avg_dx = np.mean(np.diff(x))

    min_dist_samples = max(
        1,
        int(10.0 / avg_dx)
    )

    raw_indices, _ = find_peaks(
        y,
        distance=min_dist_samples,
        prominence=0.05 * (np.max(y) - np.min(y))
    )

    refined_peaks = []

    for idx in raw_indices:

        px, py = gradient_ascent_peak(
            x,
            y,
            start_x=x[idx]
        )

        refined_peaks.append((px, py))

    if not refined_peaks:

        idx = int(np.argmax(y))

        refined_peaks.append(
            gradient_ascent_peak(
                x,
                y,
                start_x=x[idx]
            )
        )

    refined_peaks.sort(key=lambda p: p[0])

    peak_xs = [p[0] for p in refined_peaks]
    peak_ys = [p[1] for p in refined_peaks]

    delta_u = (
        list(np.diff(peak_xs))
        if len(peak_xs) >= 2
        else []
    )

    mean_delta_u = (
        float(np.mean(delta_u))
        if delta_u
        else np.nan
    )

    return peak_xs, peak_ys, delta_u, mean_delta_u


def process_selected_files(selected_records, tasks):

    processed_results = []
    summary_rows = []

    for idx, rec in enumerate(selected_records, start=1):

        fname = rec["name"]
        df = rec["df"]

        u1 = rec["U_1"]
        u3 = rec["U_3"]

        x, y = slice_by_domain(
            df,
            u_min=10.0,
            u_max=55.0
        )

        if len(x) < 3:
            print(
                f"[WARNING] Skipping {fname}: "
                f"insufficient valid points in 10-55 V range "
                f"({len(x)} found)."
            )
            continue

        peak_xs, peak_ys, delta_u, mean_delta_u = detect_all_peaks(
            x, y
        )

        gaussian_fits = (
            fit_peaks_gaussian(x, y, peak_xs, peak_ys)
            if "regression" in tasks
            else []
        )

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
            "gaussian_fits": gaussian_fits
        }

        processed_results.append(res)

        print(
            f"\n[{idx}/{len(selected_records)}] "
            f"{fname} (U_1={u1} V, U_3={u3} V)"
        )

        if "maximum_point" in tasks:

            peaks_str = ", ".join(
                f"({px:.2f} V, {py:.2f} nA)"
                for px, py in zip(peak_xs, peak_ys)
            )

            print(f"   Maximum Points : {peaks_str}")

        if "peak_distance" in tasks:

            du_str = (
                ", ".join(f"{d:.2f} V" for d in delta_u)
                if delta_u
                else "N/A (< 2 peaks)"
            )

            mean_str = (
                f"{mean_delta_u:.2f} V"
                if not np.isnan(mean_delta_u)
                else "N/A"
            )

            print(
                f"   Delta U        : [{du_str}] "
                f"| Mean Delta U = {mean_str}"
            )

        if "regression" in tasks:

            centers = ", ".join(
                f"{popt[1]:.2f} V"
                for _, _, popt in gaussian_fits
            )

            print(f"   Gaussian Fit x0: [{centers}]")

        summary_rows.append({
            "File": fname,
            "U_1 (V)": u1,
            "U_3 (V)": u3,
            "Peak Voltages (V)": "; ".join(
                f"{px:.3f}" for px in peak_xs
            ),
            "Peak Currents (nA)": "; ".join(
                f"{py:.3f}" for py in peak_ys
            ),
            "Delta U (V)": "; ".join(
                f"{d:.3f}" for d in delta_u
            ),
            "Mean Delta U (V)": (
                round(mean_delta_u, 4)
                if not np.isnan(mean_delta_u)
                else np.nan
            )
        })

    return processed_results, summary_rows
