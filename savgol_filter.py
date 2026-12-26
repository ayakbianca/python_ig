import numpy as np


def savgol_numpy(y: np.ndarray, window_length: int = 9, polyorder: int = 3) -> np.ndarray:
    """
    Filter Savitzky-Golay dari nol menggunakan NumPy (Normal Equations / OLS).
    Setara dengan scipy.signal.savgol_filter(..., mode='interp').
    """
    y = np.asarray(y, dtype=float)
    n = len(y)

    if window_length % 2 == 0 or window_length < 3:
        raise ValueError("window_length harus bilangan ganjil >= 3.")
    if polyorder >= window_length:
        raise ValueError("polyorder harus lebih kecil dari window_length.")
    if n < window_length:
        raise ValueError("Panjang data lebih kecil dari window_length.")

    m = window_length // 2
    z = np.arange(-m, m + 1, dtype=float)

    # 1. Bangun matriks Vandermonde A (ukuran W x (p+1)), kolom ke-k = z^k
    A = np.vander(z, N=polyorder + 1, increasing=True)

    # 2. Matriks proyeksi OLS: C = (A^T A)^(-1) A^T
    #    Memakai solve(A^T A, A^T) lebih stabil secara numerik daripada inv()
    C = np.linalg.solve(A.T @ A, A.T)

    # Bobot smoothing untuk titik tengah (z = 0) adalah baris ke-0 dari C
    weights = C[0]

    y_smooth = np.empty(n, dtype=float)

    # 3. Bagian tengah: konvolusi (dibalik [::-1] sesuai definisi konvolusi)
    y_smooth[m : n - m] = np.convolve(y, weights[::-1], mode="valid")

    # 4. Tepi kiri (indeks 0 .. m-1): fit 1 polinomial pada W titik pertama
    coeffs_left = C @ y[:window_length]
    y_smooth[:m] = A[:m] @ coeffs_left

    # 5. Tepi kanan (indeks n-m .. n-1): fit 1 polinomial pada W titik terakhir
    coeffs_right = C @ y[-window_length:]
    y_smooth[n - m :] = A[m + 1 :] @ coeffs_right

    return y_smooth


'''
import numpy as np

# shortcut: assumes uniform x spacing; switch to per-window OLS on (x - x[i]) if U_B step varies strongly
def savgol_numpy(y, window_length: int = 9, polyorder: int = 3) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if window_length < 3 or window_length % 2 == 0 or not (0 <= polyorder < window_length) or len(y) < window_length:
        raise ValueError("Butuh window_length ganjil >= 3, 0 <= polyorder < window_length, dan len(y) >= window_length.")

    m = window_length // 2
    A = np.vander(np.arange(-m, m + 1), polyorder + 1, increasing=True)
    C = np.linalg.pinv(A)  # SVD pinv menghindari ill-conditioning A^T A pada orde tinggi

    out = np.empty_like(y)
    out[m:-m] = np.correlate(y, C[0], mode="valid")
    out[:m] = A[:m] @ (C @ y[:window_length])
    out[-m:] = A[m + 1 :] @ (C @ y[-window_length:])
    return out


if __name__ == "__main__":
    x = np.linspace(-3, 3, 25)
    poly = x**3 - 2 * x + 1
    assert np.allclose(savgol_numpy(poly, 9, 3), poly)
    print("OK")
+ 1 :] @ coeffs_right

    return y_smooth 1 :] @ coeffs_right

    return y_smooth 1 :] @ coeffs_right

    return y_smooth
    '''