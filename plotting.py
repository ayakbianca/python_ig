from collections import defaultdict
import math
import matplotlib.pyplot as plt

from config import X_COL, Y_COL


def plot_individual(processed_results: list[dict], tasks: list[str]) -> None:
    """Plots each processed dataset on its own figure."""
    for res in processed_results:
        plt.figure(figsize=(8, 5))
        plt.plot(res["x"], res["y"], label="Data (0 -> Null)", color="steelblue")

        if "regression" in tasks:
            for i, (xf, yf, _) in enumerate(res["gaussian_fits"]):
                plt.plot(
                    xf,
                    yf,
                    "--",
                    color="darkorange",
                    label="Gaussian Fit" if i == 0 else "",
                )

        if "maximum_point" in tasks:
            plt.scatter(
                res["peak_xs"],
                res["peak_ys"],
                color="red",
                zorder=5,
                label="Local Maxima",
            )

        mean_du = res["mean_delta_u"]
        title_du = (
            f" | Mean ΔU={mean_du:.2f} V"
            if "peak_distance" in tasks and not math.isnan(mean_du)
            else ""
        )
        plt.title(f"{res['file']} | U_1={res['U_1']}V, U_3={res['U_3']}V{title_du}")
        plt.xlabel(X_COL)
        plt.ylabel(Y_COL)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()


def plot_grouped(
    processed_results: list[dict], tasks: list[str], group_key: str
) -> None:
    """Plots datasets grouped by either 'U_1' or 'U_3'."""
    other_key = "U_3" if group_key == "U_1" else "U_1"
    grouped = defaultdict(list)
    for res in processed_results:
        grouped[res[group_key]].append(res)

    for param_val, items in grouped.items():
        plt.figure(figsize=(9, 6))
        for res in items:
            mean_du = res["mean_delta_u"]
            du_lbl = (
                f", ΔŪ={mean_du:.2f}V"
                if "peak_distance" in tasks and not math.isnan(mean_du)
                else ""
            )
            lbl = f"{res['file']} ({other_key}={res[other_key]}V{du_lbl})"
            plt.plot(res["x"], res["y"], label=lbl)
            if "maximum_point" in tasks:
                plt.scatter(res["peak_xs"], res["peak_ys"], s=35)

        plt.title(f"Franck-Hertz Curves Grouped by {group_key} = {param_val} V")
        plt.xlabel(X_COL)
        plt.ylabel(Y_COL)
        plt.legend(fontsize="small")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()


def render_plots(
    processed_results: list[dict],
    tasks: list[str],
    plot_choice: str,
    show: bool = True,
) -> None:
    """Dispatches individual or grouped plotting based on user choice."""
    if not processed_results:
        return

    if plot_choice == "1":
        plot_individual(processed_results, tasks)
    elif plot_choice in ("2", "3"):
        group_key = "U_1" if plot_choice == "2" else "U_3"
        plot_grouped(processed_results, tasks, group_key)
    else:
        return

    if show:
        plt.show()
