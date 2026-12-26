import pandas as pd
from scipy.signal import savgol_filter

from config import FILTERED_Y_COLUMN, POLYORDER, WINDOW_LENGTH, X_COLUMN, Y_COLUMN


def apply_savgol_filter(
    df: pd.DataFrame,
    window_length: int = WINDOW_LENGTH,
    polyorder: int = POLYORDER,
) -> pd.DataFrame:
    # Sort by acceleration voltage before filtering so the smoothing window follows monotonic U_B
    df_filtered = (
        df.sort_values(by=X_COLUMN)
        .drop_duplicates(subset=X_COLUMN)
        .reset_index(drop=True)
        .copy()
    )

    y = df_filtered[Y_COLUMN].to_numpy()
    if len(y) < 3:
        print("Not enough data points for Savitzky-Golay filter.")
        return df_filtered

    window = min(window_length, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if window < 3:
        return df_filtered

    order = min(polyorder, window - 1)
    df_filtered[FILTERED_Y_COLUMN] = savgol_filter(y, window_length=window, polyorder=order)
    return df_filtered
