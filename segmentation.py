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