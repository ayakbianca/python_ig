from config import DATA_DIR, OUTPUT_DIR, REQUIRED_COLUMNS
from file_handler import discover_and_import_files, export_results
from option_ui import confirm_save, get_user_selections
from plotting import render_plots
from processing import analyze_records


def print_analysis_report(processed_results: list[dict], tasks: list[str]) -> None:
    """Prints per-file peak, Delta U, and Gaussian center results to the console."""
    total = len(processed_results)
    for idx, res in enumerate(processed_results, start=1):
        print(f"\n[{idx}/{total}] {res['file']} (U_1={res['U_1']} V, U_3={res['U_3']} V)")

        if "maximum_point" in tasks:
            peaks_str = ", ".join(
                f"({px:.2f} V, {py:.2f} nA)"
                for px, py in zip(res["peak_xs"], res["peak_ys"])
            )
            print(f"   Maximum Points : {peaks_str}")

        if "peak_distance" in tasks:
            du_str = (
                ", ".join(f"{d:.2f} V" for d in res["delta_u"])
                if res["delta_u"]
                else "N/A (< 2 peaks)"
            )
            print(f"   Delta U        : [{du_str}]  |  Mean Delta U = {res['mean_delta_u']:.2f} V")

        if "regression" in tasks:
            centers = ", ".join(f"{popt[1]:.2f} V" for _, _, popt in res["gaussian_fits"])
            print(f"   Gaussian Fit x0: [{centers}]")


def main() -> None:
    # 1. Discover and import CSV datasets
    file_records = discover_and_import_files(DATA_DIR, REQUIRED_COLUMNS)

    # 2. Interactive file, task, and plot-mode selection
    selected_records, tasks, plot_choice = get_user_selections(file_records)

    # 3. Run numerical analysis (domain slicing, peak detection, Gaussian fit)
    processed_results, summary_rows = analyze_records(selected_records, tasks)
    print_analysis_report(processed_results, tasks)

    # 4. Visualize results
    if "graph" in tasks:
        render_plots(processed_results, tasks, plot_choice)

    # 5. Optional export of cleaned CSVs and summary table
    if not summary_rows:
        print("\n[WARNING] No files produced valid results to save.")
        return

    if confirm_save(OUTPUT_DIR):
        saved_dir = export_results(processed_results, summary_rows, OUTPUT_DIR)
        print(f"\n[SAVED] Cleaned CSVs and summary exported to: {saved_dir}")
    else:
        print("\n[INFO] Skipping file export as requested.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Operation cancelled by user. Exiting cleanly.")
    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")
