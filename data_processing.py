
import numpy as np
import pandas as pd


def slice_by_domain(
    df: pd.DataFrame,
    u_min: float = 10.0,
    u_max: float = 55.0
):
    valid_df = df.dropna(
        subset=[
            "Acceleration voltage U_B / V",
            "Collector current I_A / nA"
        ]
    )

    mask = (
        (valid_df["Acceleration voltage U_B / V"] >= u_min) &
        (valid_df["Acceleration voltage U_B / V"] <= u_max)
    )

    sliced_df = (
        valid_df[mask]
        .sort_values(by="Acceleration voltage U_B / V")
        .reset_index(drop=True)
    )

    x = sliced_df["Acceleration voltage U_B / V"].to_numpy()
    y = sliced_df["Collector current I_A / nA"].to_numpy()

    return x, y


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
