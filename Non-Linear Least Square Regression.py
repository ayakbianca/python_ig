from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Raw Data location
main_folder = Path(r"C:\Users\bened\Institut Teknologi Bandung\Haykal Naefta Fatiha - Metode Komputasi\Raw Data Modul 04\Raw Data CSV")

def find_true_peaks(y, prominence=0.05, min_distance=15):
    """
    1. Finds all local maxima (including flat plateaus).
    2. Filters out noise peaks using topographic prominence.
    3. Keeps only the tallest peak within any min_distance window.
    """
    n = len(y)
    if n < 3:
        return []

    # 1. Local maxima (handles flat plateaus)
    local_peaks = []
    i = 1
    while i < n - 1:
        if y[i] > y[i - 1]:
            start = i
            while i < n - 1 and y[i] == y[i + 1]:
                i += 1
            if i < n - 1 and y[i] > y[i + 1]:
                local_peaks.append((start + i) // 2)
        i += 1

    # 2. Prominence filtering
    prominent_peaks = []
    for p in local_peaks:
        peak_val = y[p]

        # Walk left until a strictly higher point or start of array
        left_min = peak_val
        l = p - 1
        while l >= 0 and y[l] <= peak_val:
            if y[l] < left_min:
                left_min = y[l]
            l -= 1

        # Walk right until a strictly higher point or end of array
        right_min = peak_val
        r = p + 1
        while r < n and y[r] <= peak_val:
            if y[r] < right_min:
                right_min = y[r]
            r += 1

        if (peak_val - max(left_min, right_min)) >= prominence:
            prominent_peaks.append(p)

    # 3. Distance filtering (tallest peak wins)
    sorted_by_height = sorted(prominent_peaks, key=lambda idx: y[idx], reverse=True)
    kept = []
    for cand in sorted_by_height:
        if all(abs(cand - k) >= min_distance for k in kept):
            kept.append(cand)

    return sorted(kept)

def jacobian_multi_gaussian(x, params):
    """
    Analytical Jacobian for multi_gaussian 
    baseline + sum(A_k * exp(-(x-mu_k)^2 / (2*sigma_k^2)))
    """
    m = len(x)
    n_params = len(params)
    J = np.zeros((m, n_params), dtype=float)

    # d/d(baseline) = 1
    J[:, 0] = 1.0

    for j in range(1, n_params, 3):
        A, mu, sigma = params[j], params[j + 1], params[j + 2]
        diff = x - mu
        inv_sigma2 = 1.0 / (sigma ** 2)
        exp_term = np.exp(-0.5 * (diff ** 2) * inv_sigma2)

        J[:, j] = exp_term                                         # d/dA
        J[:, j + 1] = A * exp_term * diff * inv_sigma2             # d/dmu
        J[:, j + 2] = A * exp_term * (diff ** 2) / (sigma ** 3)    # d/dsigma

    return J

def custom_curve_fit(x, y, p0, lower_bounds, upper_bounds, max_iter=500, tol=1e-8):
    # Bounded Levenberg-Marquardt replacement for scipy.optimize.curve_fit
    theta = np.array(p0, dtype=float)
    lb = np.array(lower_bounds, dtype=float)
    ub = np.array(upper_bounds, dtype=float)
    m, n = len(x), len(theta)

    lam = 1e-3
    r = y - multi_gaussian(x, *theta)
    cost = np.dot(r, r)

    for _ in range(max_iter):
        J = jacobian_multi_gaussian(x, theta)
        JTJ = J.T @ J
        JTr = J.T @ r

        # Damped normal equation matrix
        diag_JTJ = np.diag(np.diag(JTJ))
        # Avoid zero on diagonal if a parameter is completely flat
        diag_JTJ[diag_JTJ == 0] = 1e-6
        H = JTJ + lam * diag_JTJ

        try:
            step = np.linalg.solve(H, JTr)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(H) @ JTr

        theta_new = np.clip(theta + step, lb, ub)
        r_new = y - multi_gaussian(x, *theta_new)
        cost_new = np.dot(r_new, r_new)

        if cost_new < cost:
            rel_change = abs(cost - cost_new) / max(cost, 1e-12)
            theta, r, cost = theta_new, r_new, cost_new
            lam = max(lam * 0.3, 1e-12)
            if rel_change < tol or np.linalg.norm(step) < tol:
                break
        else:
            lam = min(lam * 5.0, 1e12)

    # Estimate parameter covariance matrix (pcov)
    J = jacobian_multi_gaussian(x, theta)
    dof = max(1, m - n)
    s_sq = np.dot(r, r) / dof
    try:
        pcov = s_sq * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        pcov = s_sq * np.linalg.pinv(J.T @ J)

    return theta, pcov

def multi_gaussian(x, *params):
    """ Multi Gaussian
    The model equation is:
        I_A(I_B) = c + sum(N, k=1)[A_k exp(-(U_B-μ_k)^2/2σ^2_k)]
    Parameters: 
        baseline, A1, mu1, sigma1, A2, mu2, sigma2, ...
    """
    baseline = params[0]
    y = np.full_like(x, baseline, dtype=float)
    for i in range(1, len(params), 3):
        A, mu, sigma = params[i], params[i + 1], params[i + 2]
        y +=A * np.exp(-((x - mu) ** 2)/(2 * sigma ** 2))
    return y

def analyse_file(file_path, plot=False):
    df = pd.read_csv(file_path, sep=";", decimal=",", encoding="utf-8-sig").iloc[1:].copy()

    x = df["Acceleration voltage U_B / V"].values
    y = df["Collector current I_A / nA"].values

    # Detect and trim the rising discharge/saturation tail above 62 V
    max_y_end = np.max(y[x > 65]) if np.any(x > 65) else 0
    max_y_mid = np.max(y[(x > 10) & (x <= 62)])
    if max_y_end > max_y_mid * 1.15:
        valid_mask = (y > 0.05) & (x <= 62.0)
    else:
        valid_mask = (y > 0.05) & (x < np.max(x) - 0.5)
    x_clean = x[valid_mask]
    y_clean = y[valid_mask]

    # Sort by U_B in case any rows are out of order
    sort_idx = np.argsort(x_clean)
    x_clean = x_clean[sort_idx]
    y_clean = y_clean[sort_idx]

    # Initial peak detection to generate smart initial guesses (p0)
    peaks = find_true_peaks(y_clean, prominence=0.05, min_distance=15)
    if len(peaks) < 2:
        print(f"[WARNING] {file_path.name}: fewer than 2 peaks found.")
        return None

# Build initial guess p0 = [baseline, A1, mu1, sigma1, ...]
    baseline_guess = np.min(y_clean)
    p0 = [baseline_guess]
    lower_bounds = [0.0]
    upper_bounds = [np.max(y_clean)]

    for p in peaks:
        A_guess = y_clean[p] - baseline_guess
        mu_guess = x_clean[p]
        sigma_guess = 3.5  # typical width in Volts for Franck-Hertz peaks

        p0.extend([A_guess, mu_guess, sigma_guess])
        lower_bounds.extend([0.0, mu_guess - 5.0, 0.5])
        upper_bounds.extend([np.max(y_clean) * 1.5, mu_guess + 5.0, 15.0])

    # Non-linear least squares regression
    popt, pcov = custom_curve_fit(
        x_clean,
        y_clean,
        p0=p0,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    perr = np.sqrt(np.diag(pcov))

    # Extract fitted peak centers (mu) and their uncertainties
    peak_centers = [popt[i + 1] for i in range(1, len(popt), 3)]
    peak_errors = [perr[i + 1] for i in range(1, len(popt), 3)]

    # Calculate distances between consecutive fitted peaks
    distances = np.diff(peak_centers)
    mean_distance = np.mean(distances)
    std_distance = np.std(distances, ddof=1) if len(distances) > 1 else 0.0

    # Calculate R^2 goodness of fit
    y_fit = multi_gaussian(x_clean, *popt)
    ss_res = np.sum((y_clean - y_fit) ** 2)
    ss_tot = np.sum((y_clean - np.mean(y_clean)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    if plot:
        plt.figure(figsize=(9, 4.5))
        plt.scatter(x_clean, y_clean, s=12, color="steelblue", alpha=0.6, label="Data")
        x_smooth = np.linspace(x_clean.min(), x_clean.max(), 500)
        plt.plot(x_smooth, multi_gaussian(x_smooth, *popt), color="crimson", lw=2, label=f"Multi-Gaussian Fit ($R^2={r_squared:.4f}$)")
        for mu in peak_centers:
            plt.axvline(mu, color="gray", linestyle="--", alpha=0.5)
        plt.title(f"{file_path.name} | Mean $\\Delta U_B$ = {mean_distance:.2f} V")
        plt.xlabel("Acceleration voltage $U_B$ / V")
        plt.ylabel("Collector current $I_A$ / nA")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

    row = {
        "file": file_path.name,
        "num_peaks": len(peak_centers),
        "mean_distance_V": round(mean_distance, 3),
        "std_distance_V": round(std_distance, 3),
        "R_squared": round(r_squared, 5),
    }

    # Add each peak position and error as its own column
    for i, (mu, err) in enumerate(zip(peak_centers, peak_errors), start=1):
        row[f"peak_{i}_V"] = round(mu, 3)
        row[f"peak_{i}_err_V"] = round(err, 3)

    # Add each distance between consecutive peaks as its own column
    for i, d in enumerate(distances, start=1):
        row[f"distance_{i}_{i+1}_V"] = round(d, 3)

    return row

# Process all 15 CSV files in the folder
results = []
csv_files = sorted(main_folder.glob("*.csv"))
print(f"Found {len(csv_files)} CSV files in {main_folder}.")

for csv_file in csv_files:
    res = analyse_file(csv_file, plot=True)  # Set plot=True to inspect each fit
    if res:
        results.append(res)

# Save summary table
summary_df = pd.DataFrame(results)

base_cols = ["file", "num_peaks", "mean_distance_V", "std_distance_V", "R_squared"]
peak_cols = sorted([c for c in summary_df.columns if c.startswith("peak_")])
dist_cols = sorted([c for c in summary_df.columns if c.startswith("distance_")])
summary_df = summary_df[base_cols + peak_cols + dist_cols]

print(summary_df[base_cols].to_string(index=False))
plt.show()