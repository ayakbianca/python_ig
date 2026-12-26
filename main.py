from pathlib import Path

from config import DATA_FOLDER, OUTPUT_FOLDER
from data_validating import (
    group_datasets_by_params,
    load_datasets,
    save_cleaned_grouped,
    save_cleaned_individual,
)
from filtering import apply_savgol_filter
from plotting import graph_grouped, graph_individual, show_plots
from segmentation import save_segments, segment_by_voltage


def _prepare_output_dirs(mode_name: str, output_root: Path = OUTPUT_FOLDER) -> tuple[Path, Path, Path]:
    base = output_root / mode_name
    dirs = (base / "cleaned", base / "continuous", base / "png")
    for sub in dirs:
        sub.mkdir(parents=True, exist_ok=True)
    return dirs


def run_pipeline(
    mode: str,
    data_folder: Path = DATA_FOLDER,
    output_root: Path = OUTPUT_FOLDER,
    domain_ranges: dict | None = None,
    show: bool = True,
) -> dict:
    raw_datasets = load_datasets(data_folder)
    if not raw_datasets:
        print("No datasets available to process.")
        return {}

    filtered = {name: apply_savgol_filter(df) for name, df in raw_datasets.items()}

    if domain_ranges:
        seg_dir = output_root / "segments"
        for name, df in filtered.items():
            save_segments(segment_by_voltage(df, domain_ranges), seg_dir, name)

    if mode == "2":
        cleaned_dir, continuous_dir, png_dir = _prepare_output_dirs("Grouped", output_root)
        grouped = group_datasets_by_params(filtered)
        print(f"\nFound {len(grouped)} parameter groups:")
        for group_name, trials in grouped.items():
            print(f"  - {group_name}: {list(trials.keys())}")
            save_cleaned_grouped(group_name, trials, cleaned_dir)
            graph_grouped(group_name, trials, continuous_dir, png_dir, close_fig=not show)
    elif mode == "1":
        cleaned_dir, continuous_dir, png_dir = _prepare_output_dirs("Individual", output_root)
        for sample_name, df in filtered.items():
            save_cleaned_individual(sample_name, df, cleaned_dir)
            graph_individual(sample_name, df, continuous_dir, png_dir, close_fig=not show)
    else:
        raise ValueError(f"Invalid mode '{mode}'. Choose '1' (Individual) or '2' (Grouped).")

    if show:
        show_plots()
    return filtered


def main():
    print("\n================================")
    print("FRANCK-HERTZ PROCESSING PIPELINE")
    print("================================")

    while True:
        choice = input("\nChoose processing mode, [1] Individual or [2] Grouped (1/2): ").strip()
        if choice in ("1", "2"):
            break
        print("Invalid choice. Please enter 1 or 2.")

    run_pipeline(mode=choice, show=True)


if __name__ == "__main__":
    main()
