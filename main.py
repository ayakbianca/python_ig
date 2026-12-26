# main awal
import re
from collections import defaultdict

import pandas as pd
import matplotlib.pyplot as plt

from data_processing import (
    folder,
    load_datasets,
    plot_raw_data,
    graph_individual,
    graph_grouped
)

from filtering import apply_savgol_filter

def main():

    # 1. LOAD, VALIDATE, AND CLEAN DATA

    print("\n================================")
    print("LOADING AND VALIDATING DATA")
    print("================================")

    datasets = load_datasets()

    if not datasets:
        print("No datasets available to process.")
        return

    print(f"\nTotal datasets loaded: {len(datasets)}")

    # 2. SELECT PROCESSING MODE

    if not datasets:
        print("No datasets available to process.")
    else:
        choice = input("\nChoose processing mode, [1] Individual or [2] Grouped by parameters (1/2): ").strip()

        if choice == "2":
            base_output = folder.parent / "Processed_Output" / "Grouped (5 subgroups)"
            cleaned_folder = base_output / "cleaned"
            continuous_folder = base_output / "continuous"
            png_folder = base_output / "png"

            for sub in (cleaned_folder, continuous_folder, png_folder):
                sub.mkdir(parents=True, exist_ok=True)

            # Group datasets by parameter prefix (removes _DATA1, _DATA2, _DATA3, etc.)
            grouped_datasets = defaultdict(dict)
            for sample_name, df in datasets.items():
                group_key = re.sub(r"_DATA\d+$", "", sample_name, flags=re.IGNORECASE)
                grouped_datasets[group_key][sample_name] = df

            print(f"\nFound {len(grouped_datasets)} parameter groups:")
            for group_name, trials in grouped_datasets.items():
                print(f"  - {group_name}: {list(trials.keys())}")

                # Combine cleaned DataFrames into one CSV with a 'Trial' column
                combined_list = []
                for trial_name, df_trial in trials.items():
                    df_copy = df_trial.copy()
                    df_copy.insert(0, "Trial", trial_name)
                    combined_list.append(df_copy)

                df_grouped_cleaned = pd.concat(combined_list, ignore_index=True)
                df_grouped_cleaned.to_csv(cleaned_folder / f"{group_name}_grouped_cleaned.csv", index=False)

                # Generate 1 combined graph per group (5 images total)
                graph_grouped(group_name, trials, continuous_folder, png_folder)

        else:
            base_output = folder.parent / "Processed_Output" / "Individual"
            cleaned_folder = base_output / "cleaned"
            continuous_folder = base_output / "continuous"
            png_folder = base_output / "png"

            for sub in (cleaned_folder, continuous_folder, png_folder):
                sub.mkdir(parents=True, exist_ok=True)
            for sample_name, df in datasets.items():
                df.to_csv(cleaned_folder / f"{sample_name}_cleaned.csv", index=False)
                graph_individual(sample_name, df, continuous_folder, png_folder)
        plt.show()

if __name__ == "__main__":
    main()
