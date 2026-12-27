import numpy as np
from scipy.optimize import curve_fit

from segmentation import slice_by_domain
from peak_detection import detect_all_peaks
from savgol_filter import savgol_numpy


# 1. GAUSSIAN MODEL

def gaussian_model(x, a, x0, sigma, offset):
    return (
        a * np.exp(-((x - x0) ** 2) / (2 * sigma ** 2))
        + offset
    )


# 2. GAUSSIAN FITTING

def fit_peaks_gaussian(x, y, peak_xs, peak_ys):

    fits = []

    for px, py in zip(peak_xs, peak_ys):

        window_mask = (
            (x >= px - 2.5) &
            (x <= px + 2.5)
        )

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


# 3. PEAK ANALYSIS

def process_selected_files(
    selected_records,
    tasks,
    peak_method="gradient_ascent",
    use_savgol=False
):

    processed_results = []
    summary_rows = []

    for idx, rec in enumerate(selected_records, start=1):

        fname = rec["name"]
        df = rec["df"]

        u1 = rec["U_1"]
        u3 = rec["U_3"]

        # A. Domain Segmentation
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

        if use_savgol and len(y) >= 9:
            y = savgol_numpy(y, 9, 3)

        # B. Peak Detection
        peak_xs = detect_all_peaks(
            x,
            y,
            method=peak_method
        )

        peak_xs = list(peak_xs)

        peak_ys = [
            float(np.interp(px, x, y))
            for px in peak_xs
        ]

        # C. Peak Distance (Delta U)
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

        # D. Gaussian Fitting
        gaussian_fits = (
            fit_peaks_gaussian(
                x, y, peak_xs, peak_ys
            )
            if "regression" in tasks
            else []
        )

        # E. Store Results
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
