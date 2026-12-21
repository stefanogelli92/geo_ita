"""Generate the README figures with python -m examples.map_layers."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from geo_ita.data import get_df_regioni
from geo_ita.plot import plot_map, plot_point_map


def main():
    output = Path(__file__).resolve().parents[1] / "docs" / "assets"
    output.mkdir(parents=True, exist_ok=True)
    monthly = pd.DataFrame({
        "codice_regione": [9, 10, 11, 12, 13],
        "January": [820, 240, 460, 960, 350],
        "February": [1230, 360, 690, 1440, 525],
        "returns": [2.4, 5.0, 3.8, 1.9, 3.1],
    })
    regions = get_df_regioni().merge(monthly, on="codice_regione")
    regions = regions.rename(columns={"denominazione_regione": "region"})

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    plot_map(regions, "January", ax=axes[0], title="January deliveries and return rate",
             legend_label="Deliveries", labels="{region}\n{returns:.1f}%", show_plot=False)
    plot_map(regions, "returns", ax=axes[1], title="Return rate",
             breaks=[3, 4], labels="{returns:.1f}%", label_box=True,
             legend_label="Returns (%)", show_plot=False)
    fig.savefig(output / "guide-labels.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    for ax, month in zip(axes, ["January", "February"]):
        plot_map(regions, month, ax=ax, title=month, labels=True,
                 vmin=0, vmax=1500, legend_label="Deliveries", show_plot=False)
    fig.savefig(output / "guide-months.png", dpi=150)
    plt.close(fig)

    hubs = pd.DataFrame({
        "site": list("ABCDE"),
        "lon": [11.25, 12.39, 13.52, 12.49, 14.21],
        "lat": [43.77, 43.11, 43.62, 41.90, 42.46],
        "staff": [40, 10, 20, 80, 20],
    })
    ax = plot_map(regions, "January", title="January deliveries and staff by site",
                  legend_label="Deliveries", show_plot=False)
    plot_point_map(hubs, longitude_column="lon", latitude_column="lat",
                   size_column="staff", labels="{site} · {staff}", color="#df5b29",
                   ax=ax, overlay=True, show_plot=False)
    ax.figure.savefig(output / "guide-overlay.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
