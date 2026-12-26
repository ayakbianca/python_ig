import numpy as np


def finite_difference(
    x: np.ndarray,
    y: np.ndarray
) -> np.ndarray:

    if len(x) < 2:
        raise ValueError("At least two data points are required.")

    dydx = np.zeros_like(y, dtype=float)

    dydx[0] = (y[1] - y[0]) / (x[1] - x[0])
    dydx[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])

    dydx[1:-1] = (
        (y[2:] - y[:-2]) /
        (x[2:] - x[:-2])
    )

    return dydx