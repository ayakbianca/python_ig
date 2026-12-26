
from pathlib import Path

import pandas as pd
import questionary


def safe_save_csv(df, path: Path):

    temp_path = path.with_suffix(".tmp")

    try:
        df.to_csv(temp_path, index=False)

        if temp_path.exists() and temp_path.stat().st_size > 0:
            temp_path.replace(path)
            return True

        print(f"[WARNING] Export verification failed: {path.name}")
        return False

    except PermissionError:
        print(
            f"[ERROR] Cannot write '{path.name}'. "
            "Close it if open in Excel."
        )
        return False

    except OSError as e:
        print(f"[ERROR] Failed to save '{path.name}': {e}")
        return False

    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def save_results(processed_results, summary_rows, output_folder):

    if not summary_rows:
        print("\n[WARNING] No files produced valid results to save.")
        return

    save_choice = questionary.select(
        f"Save cleaned CSVs and analysis summary to '{output_folder}'?",
        choices=[
            questionary.Choice("Yes, save files", value="yes"),
            questionary.Choice("No, skip saving", value="no")
        ]
    ).ask()

    if save_choice is None:
        raise KeyboardInterrupt("Selection cancelled by user.")

    if save_choice == "no":
        print("\n[INFO] Skipping file export as requested.")
        return

    output_folder.mkdir(parents=True, exist_ok=True)

    for res in processed_results:

        save_path = output_folder / f"cleaned_{res['file']}"

        safe_save_csv(
            res["df"],
            save_path
        )

    summary_df = pd.DataFrame(summary_rows)

    summary_path = output_folder / "analysis_summary.csv"

    if safe_save_csv(summary_df, summary_path):
        print(
            f"\n[SAVED] Cleaned CSVs and summary exported to: "
            f"{output_folder}"
        )
