
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def plot_results(processed_results, tasks, plot_choice):

    if plot_choice == "1":

        for res in processed_results:

            plt.figure(figsize=(8, 5))

            plt.plot(
                res["x"],
                res["y"],
                label="Data (0 -> Null)",
                color="steelblue"
            )

            if "regression" in tasks:

                for i, (xf, yf, _) in enumerate(
                    res["gaussian_fits"]
                ):

                    plt.plot(
                        xf,
                        yf,
                        "--",
                        color="darkorange",
                        label="Gaussian Fit" if i == 0 else ""
                    )

            if "maximum_point" in tasks:

                plt.scatter(
                    res["peak_xs"],
                    res["peak_ys"],
                    color="red",
                    zorder=5,
                    label="Local Maxima"
                )

            title_du = ""

            if (
                "peak_distance" in tasks
                and not np.isnan(res["mean_delta_u"])
            ):

                title_du = (
                    f" | Mean ΔU={res['mean_delta_u']:.2f} V"
                )

            plt.title(
                f"{res['file']} | "
                f"U_1={res['U_1']}V, "
                f"U_3={res['U_3']}V"
                f"{title_du}"
            )

            plt.xlabel("Acceleration Voltage U_B / V")
            plt.ylabel("Collector Current I_A / nA")

            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

        plt.show()

    elif plot_choice in ("2", "3"):

        group_key = (
            "U_1" if plot_choice == "2"
            else "U_3"
        )

        grouped = defaultdict(list)

        for res in processed_results:
            grouped[res[group_key]].append(res)

        for param_val, items in grouped.items():

            plt.figure(figsize=(9, 6))

            for res in items:

                other_key = (
                    "U_3" if group_key == "U_1"
                    else "U_1"
                )

                du_lbl = ""

                if (
                    "peak_distance" in tasks
                    and not np.isnan(res["mean_delta_u"])
                ):

                    du_lbl = (
                        f", ΔŪ={res['mean_delta_u']:.2f}V"
                    )

                lbl = (
                    f"{res['file']} "
                    f"({other_key}={res[other_key]}V{du_lbl})"
                )

                plt.plot(
                    res["x"],
                    res["y"],
                    label=lbl
                )

                if "maximum_point" in tasks:

                    plt.scatter(
                        res["peak_xs"],
                        res["peak_ys"],
                        s=35
                    )

            plt.title(
                f"Franck-Hertz Curves Grouped by "
                f"{group_key} = {param_val} V"
            )

            plt.xlabel("Acceleration Voltage U_B / V")
            plt.ylabel("Collector Current I_A / nA")

            plt.legend(fontsize="small")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

        plt.show()
