from pathlib import Path
import questionary


def get_user_selections(file_records: list[dict]) -> tuple[list[dict], list[str], str]:
    """
    Interactive terminal checklists for choosing files freely,
    selecting analysis outputs, and choosing plot layout.
    """
    if not file_records:
        raise ValueError("No valid files available to select.")

    while True:
        filter_mode = questionary.select(
            "How would you like to choose your files?",
            choices=[
                "Pick freely from all detected files (Checklist)",
                "Filter by U_1 and U_3 parameters first, then pick files",
            ],
        ).ask()

        if filter_mode is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        candidate_records = file_records

        if filter_mode.startswith("Filter"):
            available_u1 = sorted({r["U_1"] for r in file_records})
            chosen_u1 = questionary.checkbox(
                "Select U_1 values:",
                choices=[
                    questionary.Choice(f"U_1 = {v} V", value=v, checked=True)
                    for v in available_u1
                ],
                validate=lambda sel: True
                if len(sel) > 0
                else "Select at least one U_1 value (use Spacebar).",
            ).ask()
            if chosen_u1 is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

            u1_filtered = [r for r in file_records if r["U_1"] in chosen_u1]
            available_u3 = sorted({r["U_3"] for r in u1_filtered})

            chosen_u3 = questionary.checkbox(
                "Select U_3 values:",
                choices=[
                    questionary.Choice(f"U_3 = {v} V", value=v, checked=True)
                    for v in available_u3
                ],
                validate=lambda sel: True
                if len(sel) > 0
                else "Select at least one U_3 value (use Spacebar).",
            ).ask()
            if chosen_u3 is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

            candidate_records = [r for r in u1_filtered if r["U_3"] in chosen_u3]

        file_choices = [
            questionary.Choice(
                title=f"{r['name']}  [Content: U_1={r['U_1']} V, U_3={r['U_3']} V]",
                value=r,
            )
            for r in candidate_records
        ]

        selected_records = questionary.checkbox(
            "Select CSV files to process (Space = toggle, a = all, i = invert, Enter = confirm):",
            choices=file_choices,
            validate=lambda sel: True
            if len(sel) > 0
            else "No files selected! Press Spacebar to select at least one file before pressing Enter.",
        ).ask()

        if selected_records is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        tasks = questionary.checkbox(
            "Select processing & output tasks:",
            choices=[
                questionary.Choice("Graph (Plot curves)", value="graph", checked=True),
                questionary.Choice("Regression (Gaussian peak fit)", value="regression", checked=True),
                questionary.Choice("Maximum point (Local peaks)", value="maximum_point", checked=True),
                questionary.Choice("Distance between peaks (Delta U)", value="peak_distance", checked=True),
            ],
            validate=lambda sel: True
            if len(sel) > 0
            else "Select at least one processing task (use Spacebar).",
        ).ask()

        if tasks is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        plot_choice = "1"
        if "graph" in tasks:
            plot_choice = questionary.select(
                "Select graph grouping mode:",
                choices=[
                    questionary.Choice("Plot each file individually", value="1"),
                    questionary.Choice("Group curves by U_1", value="2"),
                    questionary.Choice("Group curves by U_3", value="3"),
                ],
            ).ask()
            if plot_choice is None:
                raise KeyboardInterrupt("Selection cancelled by user.")

        print("\n" + "=" * 50)
        print("REVIEW YOUR SELECTION")
        print("=" * 50)
        print(f"Files ({len(selected_records)} selected):")
        for r in selected_records:
            print(f"  - {r['name']} (U_1={r['U_1']} V, U_3={r['U_3']} V)")
        print(f"Tasks : {', '.join(tasks)}")
        if "graph" in tasks:
            plot_labels = {"1": "Individual", "2": "Group by U_1", "3": "Group by U_3"}
            print(f"Plot  : {plot_labels[plot_choice]}")
        print("=" * 50 + "\n")

        action = questionary.select(
            "Proceed to data processing with these settings?",
            choices=[
                questionary.Choice("Yes, proceed to data processing", value="proceed"),
                questionary.Choice("No, re-select files and options", value="recheck"),
            ],
        ).ask()

        if action is None:
            raise KeyboardInterrupt("Selection cancelled by user.")
        if action == "proceed":
            return selected_records, tasks, plot_choice


def confirm_save(output_dir: Path) -> bool:
    """Asks the user whether to export cleaned CSVs and the summary report."""
    print("")
    save_choice = questionary.select(
        f"Save cleaned CSVs and analysis summary to '{output_dir}'?",
        choices=[
            questionary.Choice("Yes, save files", value="yes"),
            questionary.Choice("No, skip saving", value="no"),
        ],
    ).ask()

    if save_choice is None:
        raise KeyboardInterrupt("Selection cancelled by user.")
    return save_choice == "yes"
