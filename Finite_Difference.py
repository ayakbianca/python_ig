import numpy as np


def finite_difference(x, y) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)

    if n < 2 or len(y) != n:
        raise ValueError("x dan y harus sama panjang dan minimal 2 titik.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x harus terurut menaik tanpa duplikat (dx > 0).")

    dydx = np.empty(n, dtype=float)

    # Ujung kiri: Forward Difference
    dydx[0] = (y[1] - y[0]) / (x[1] - x[0])

    # Titik tengah: Central Differencegi
    for i in range(1, n - 1):
        dydx[i] = (y[i + 1] - y[i - 1]) / (x[i + 1] - x[i - 1])

    # Ujung kanan: Backward Difference
    dydx[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])

    return dydx


if __name__ == "__main__":
    x = np.linspace(0, 10, 50)
    assert np.allclose(finite_difference(x, x**2)[1:-1], 2 * x[1:-1])
    assert np.allclose(finite_difference(x, 3 * x + 2), 3.0)
    print("OK")