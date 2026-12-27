
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from Finite_Difference import finite_difference


# Menghitung turunan pertama dan kedua secara numerik dengan memanggil fungsi finite_difference.
def calculate_derivatives(x, y):
    first_derivative = finite_difference(x, y)
    second_derivative = finite_difference(x, first_derivative)
    return first_derivative, second_derivative


# 1. GRADIENT ASCENT

def gradient_ascent_peak(
    x,
    y,
    start_x,
    learning_rate=0.02,
    tolerance=1e-5,
    max_iterations=500
):

#  Mencari posisi maksimum menggunakan Gradient Ascent.

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    first_derivative, _ = calculate_derivatives(x, y)

    gradient_function = lambda value: np.interp(
        value, x, first_derivative
    )

    current_x = float(start_x)

    for _ in range(max_iterations):
        gradient = gradient_function(current_x)

        next_x = current_x + learning_rate * gradient
        next_x = np.clip(next_x, x.min(), x.max())

        if abs(next_x - current_x) < tolerance:
            break

        current_x = next_x

    peak_y = np.interp(current_x, x, y)

    return current_x, peak_y


# 4. DETEKSI KANDIDAT PUNCAK

def detect_candidate_peaks(
    x,
    y,
    min_distance=10,
    prominence_ratio=0.05
):
    # Deteksi kandidat puncak menggunakan scipy.find_peaks.

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        return np.array([], dtype=int)

    average_dx = np.mean(np.diff(x))

    distance = max(1, int(min_distance / average_dx))

    prominence = prominence_ratio * (np.max(y) - np.min(y))

    peak_indices, _ = find_peaks(
        y,
        distance=distance,
        prominence=prominence
    )

    return peak_indices


# 5. PENCARIAN PUNCAK DENGAN METODE PILIHAN

def refine_peak(x, y, start_x, method="gradient_ascent"):

    #Memperhalus posisi puncak menggunakan metode tertentu.

    if method == "gradient_ascent":
        return gradient_ascent_peak(x, y, start_x)

    elif method == "newton_raphson":
        return newton_raphson_peak(x, y, start_x)

    elif method == "bisection":
        index = np.searchsorted(x, start_x)

        left_index = max(0, index - 1)
        right_index = min(len(x) - 1, index + 1)

        return bisection_peak(
            x,
            y,
            x[left_index],
            x[right_index]
        )

    else:
        raise ValueError(f"Metode tidak dikenal: {method}")


def detect_all_peaks(
    x,
    y,
    min_distance=10,
    prominence_ratio=0.05,
    method="gradient_ascent"
):
    # Mendeteksi seluruh kandidat puncak dan memperhalus
    # posisi setiap puncak menggunakan metode pilihan.

    # Mengembalikan array posisi puncak (x).


    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.array([])

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    peak_indices = detect_candidate_peaks(
        x,
        y,
        min_distance,
        prominence_ratio
    )

    refined_peaks = []

    for index in peak_indices:
        start_x = x[index]

        result = refine_peak(
            x,
            y,
            start_x,
            method
        )

        if result is not None:
            peak_x, _ = result
            refined_peaks.append(peak_x)

    # Jika tidak ditemukan kandidat, gunakan maksimum global.
    if not refined_peaks:
        index = np.argmax(y)
        refined_peaks.append(x[index])

    return np.array(sorted(refined_peaks))


