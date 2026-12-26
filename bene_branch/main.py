from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import questionary

from file_handler import (
    main_folder,
    output_folder,
    REQUIRED_COLUMNS,
    discover_and_import_files,
    safe_save_csv,
)
from processing import (
    slice_by_domain,
    detect_all_peaks,
    fit_peaks_gaussian,
)
from option_ui import get_user_selections

def main():
    # Import files, check parameters from content, convert 0 -> null, save locally
    file_records = discover_and_import_files(main_folder, REQUIRED_COLUMNS)

    # Interactive checklist selection
    selected_records, tasks, plot_choice = get_user_selections(file_records)

    processed_results = []
    summary_rows = []

    # Process selected files
    for idx, rec in enumerate(selected_records, start=1):
        fname = rec["name"]
        df = rec["df"]
        u1, u3 = rec["U_1"], rec["U_3"]

        x, y = slice_by_domain(df, u_min=10.0, u_max=55.0)

        """
        if a file has fewer than 3 valid data points in that voltage range, 
        the loop immediately skips the rest of the math 
        (detect_all_peaks, fit_peaks_gaussian, and adding it to summary_rows) 
        and moves straight to the next file.
        """
        if len(x) < 3:
            print(f"[WARNING] Skipping {fname}: insufficient valid points in 10–55 V range ({len(x)} found).")
            continue

        peak_xs, peak_ys, delta_u, mean_delta_u = detect_all_peaks(x, y)
        gaussian_fits = fit_peaks_gaussian(x, y, peak_xs, peak_ys) if "regression" in tasks else []

        res = {
            "file": fname,
            "U_1": u1,
            "U_3": u3,
            "df": df,
            "x": x,
            "y": y,
            "peak_xs": peak_xs,
            "peak_ys": peak_ys,
            "delta_u": delta_u,
            "mean_delta_u": mean_delta_u,
            "gaussian_fits": gaussian_fits,
        }
        processed_results.append(res)

        print(f"\n[{idx}/{len(selected_records)}] {fname} (U_1={u1} V, U_3={u3} V)")
        if "maximum_point" in tasks:
            peaks_str = ", ".join([f"({px:.2f} V, {py:.2f} nA)" for px, py in zip(peak_xs, peak_ys)])
            print(f"   Maximum Points : {peaks_str}")
        if "peak_distance" in tasks:
            du_str = ", ".join([f"{d:.2f} V" for d in delta_u]) if delta_u else "N/A (< 2 peaks)"
            print(f"   Delta U        : [{du_str}]  |  Mean Delta U = {mean_delta_u:.2f} V")
        if "regression" in tasks:
            centers = ", ".join([f"{popt[1]:.2f} V" for _, _, popt in gaussian_fits])
            print(f"   Gaussian Fit x0: [{centers}]")

        summary_rows.append({
            "File": fname,
            "U_1 (V)": u1,
            "U_3 (V)": u3,
            "Peak Voltages (V)": "; ".join(f"{px:.3f}" for px in peak_xs),
            "Peak Currents (nA)": "; ".join(f"{py:.3f}" for py in peak_ys),
            "Delta U (V)": "; ".join(f"{d:.3f}" for d in delta_u),
            "Mean Delta U (V)": round(mean_delta_u, 4) if not np.isnan(mean_delta_u) else np.nan
        })

    # Plotting ("graph" task)
    if "graph" in tasks:
        if plot_choice == "1":
            for res in processed_results:
                plt.figure(figsize=(8, 5))
                plt.plot(res["x"], res["y"], label="Data (0 -> Null)", color="steelblue")

                if "regression" in tasks:
                    for i, (xf, yf, _) in enumerate(res["gaussian_fits"]):
                        plt.plot(xf, yf, "--", color="darkorange", label="Gaussian Fit" if i == 0 else "")

                if "maximum_point" in tasks:
                    plt.scatter(res["peak_xs"], res["peak_ys"], color="red", zorder=5, label="Local Maxima")

                title_du = f" | Mean ΔU={res['mean_delta_u']:.2f} V" if "peak_distance" in tasks and not np.isnan(res["mean_delta_u"]) else ""
                plt.title(f"{res['file']} | U_1={res['U_1']}V, U_3={res['U_3']}V{title_du}")
                plt.xlabel("Acceleration Voltage U_B / V")
                plt.ylabel("Collector Current I_A / nA")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
            plt.show()

        elif plot_choice in ("2", "3"):
            group_key = "U_1" if plot_choice == "2" else "U_3"
            grouped = defaultdict(list)
            for res in processed_results:
                grouped[res[group_key]].append(res)

            for param_val, items in grouped.items():
                plt.figure(figsize=(9, 6))
                for res in items:
                    other_key = "U_3" if group_key == "U_1" else "U_1"
                    du_lbl = f", ΔŪ={res['mean_delta_u']:.2f}V" if "peak_distance" in tasks and not np.isnan(res["mean_delta_u"]) else ""
                    lbl = f"{res['file']} ({other_key}={res[other_key]}V{du_lbl})"
                    plt.plot(res["x"], res["y"], label=lbl)
                    if "maximum_point" in tasks:
                        plt.scatter(res["peak_xs"], res["peak_ys"], s=35)
                plt.title(f"Franck-Hertz Curves Grouped by {group_key} = {param_val} V")
                plt.xlabel("Acceleration Voltage U_B / V")
                plt.ylabel("Collector Current I_A / nA")
                plt.legend(fontsize="small")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
            plt.show()

    # Option to save processed data in {output_folder}
    if summary_rows:
        print("")
        save_choice = questionary.select(
            f"Save cleaned CSVs and analysis summary to '{output_folder}'?",
            choices=[
                questionary.Choice("Yes, save files", value="yes"),
                questionary.Choice("No, skip saving", value="no"),
            ]
        ).ask()

        if save_choice is None:
            raise KeyboardInterrupt("Selection cancelled by user.")

        if save_choice == "yes":
            output_folder.mkdir(parents=True, exist_ok=True)

            for res in processed_results:
                save_path = output_folder / f"cleaned_{res['file']}"
                safe_save_csv(res["df"], save_path)

            summary_df = pd.DataFrame(summary_rows)
            summary_path = output_folder / "analysis_summary.csv"
            safe_save_csv(summary_df, summary_path)
            print(f"\n[SAVED] Cleaned CSVs and summary exported to: {output_folder}")
        else:
            print("\n[INFO] Skipping file export as requested.")
    else:
        print("\n[WARNING] No files produced valid results to save.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Operation cancelled by user. Exiting cleanly.")
    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")