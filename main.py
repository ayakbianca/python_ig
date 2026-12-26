
from pathlib import Path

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

    # 3. Data processing and peak analysis
    processed_results, summary_rows = process_selected_files(
        selected_records,
        tasks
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
