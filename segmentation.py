from pathlib import Path
import pandas as pd

from config import X_COLUMN, Y_COLUMN


def segment_by_voltage(
    df: pd.DataFrame,
    domain_ranges: dict,
    voltage_column: str = X_COLUMN,
) -> dict:
    if voltage_column not in df.columns:
        raise ValueError(f"Column '{voltage_column}' not found in dataset.")

    segmented_data = {}
    for i, (domain_name, (lower, upper)) in enumerate(domain_ranges.items()):
        if lower >= upper:
            raise ValueError(f"Invalid voltage range for {domain_name}.")

        if i == len(domain_ranges) - 1:
            mask = (df[voltage_column] >= lower) & (df[voltage_column] <= upper)
        else:
            mask = (df[voltage_column] >= lower) & (df[voltage_column] < upper)

        domain_df = df.loc[mask].copy().reset_index(drop=True)
        if domain_df.empty:
            print(f"Warning: {domain_name} contains no data.")
        else:
            segmented_data[domain_name] = domain_df

        print(f"{domain_name}: {len(domain_df)} data points ({lower} - {upper} V)")

    return segmented_data


def save_segments(segmented_data: dict, output_folder: Path, sample_name: str):
    """Save each segmented domain as a separate CSV file."""
    output_folder.mkdir(parents=True, exist_ok=True)
    for domain_name, domain_df in segmented_data.items():
        safe_name = domain_name.replace(" ", "_")
        output_path = output_folder / f"{sample_name}_{safe_name}.csv"
        domain_df.to_csv(output_path, index=False)
        print(f"Saved: {output_path.name}")


def plot_segments(sample_name: str, segmented_data: dict):
    """Plot each domain separately."""
    import matplotlib.pyplot as plt

    for domain_name, domain_df in segmented_data.items():
        plt.figure(figsize=(8, 5))
        plt.plot(domain_df[X_COLUMN], domain_df[Y_COLUMN], "o-", markersize=3)
        plt.title(f"{sample_name} - {domain_name}")
        plt.xlabel("Acceleration Voltage $U_B$ (V)")
        plt.ylabel("Collector Current $I_A$ (nA)")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()
