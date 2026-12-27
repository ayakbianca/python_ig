from pathlib import Path
import questionary

from validating import (
    discover_and_import_files,
    get_user_selections
)

from peak_analysis import process_selected_files
from plotting import plot_results
from exporting import save_results


# Location of raw data
MAIN_FOLDER = Path(__file__).parent / "Data"

# Location of saved data
OUTPUT_FOLDER = MAIN_FOLDER / "Processed_Dataset"


def main():

    # 1. Import data and validation
    file_records = discover_and_import_files(MAIN_FOLDER)

    # 2. User input and parameter selection
    selected_records, tasks, plot_choice = get_user_selections(
        file_records
    )

#metode mana
    peak_method = questionary.select(
        "Select peak detection method:",
        choices=[
            questionary.Choice(
                "Gradient Ascent",
                value="gradient_ascent"
            ),
            questionary.Choice(
                "Newton-Raphson",
                value="newton_raphson"
            ),
            questionary.Choice(
                "Bisection",
                value="bisection"
            )
        ]
    ).ask()

    if peak_method is None:
        raise KeyboardInterrupt(
            "Peak detection selection cancelled."
        )

    print(f"\nSelected method: {peak_method}")
    
    use_savgol = questionary.select(
        "Select data preprocessing:",
        choices=[
            questionary.Choice("Filter Savitzky-Golay", value=True),
            questionary.Choice("Data Mentah (tanpa filter)", value=False),
        ],
    ).ask()

    if use_savgol is None:
        raise KeyboardInterrupt("Preprocessing selection cancelled.")

    print(f"Selected filter: {'Savitzky-Golay' if use_savgol else 'Raw'}")

    # 3. Data processing and peak analysis
    processed_results, summary_rows = process_selected_files(
        selected_records,
        tasks,
        peak_method,
        use_savgol
    )

    # 4. Plotting
    if "graph" in tasks and processed_results:

        plot_results(
            processed_results,
            tasks,
            plot_choice
        )

    # 5. Export results
    save_results(
        processed_results,
        summary_rows,
        OUTPUT_FOLDER
    )


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print(
            "\n[INFO] Operation cancelled by user. "
            "Exiting cleanly."
        )

    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")