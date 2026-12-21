"""Run python -m examples.map_layers to regenerate the static delivery maps."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from geo_ita.plot import plot_choropleth_map_regionale, plot_point_map


def main():
    output = Path(__file__).resolve().parents[1] / "docs" / "assets"
    output.mkdir(parents=True, exist_ok=True)
    monthly = pd.DataFrame({
        "region": ["Toscana", "Umbria", "Marche", "Lazio", "Abruzzo"],
        "January": [820, 240, 460, 960, 350],
        "February": [1230, 360, 690, 1440, 525],
        "returns": [2.4, 5.0, 3.8, 1.9, 3.1],
    })
    names = monthly["region"].tolist()
    plot_choropleth_map_regionale(
        monthly, "region", "January", filter_regione=names,
        title="January deliveries", fig_size=(6, 5), facecolor=False,
        cmap="YlGnBu", labels=True, show_plot=False,
    )
    plt.gcf().savefig(output / "guide-deliveries.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    for ax, month in zip(axes, ["January", "February"]):
        plot_choropleth_map_regionale(
            monthly, "region", month, ax=ax, filter_regione=names,
            cmap="YlGnBu", vmin=0, vmax=1500, labels=True,
            legend_label="Deliveries", show_plot=False,
        )
        ax.set_title(month)
    plt.gcf().savefig(output / "guide-months.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    plot_choropleth_map_regionale(
        monthly, "region", "January", ax=axes[0], filter_regione=names,
        cmap="YlGnBu", labels="{region}\n{returns:.1f}%",
        legend_label="Deliveries", show_plot=False,
    )
    axes[0].set_title("January deliveries and return rate")
    plot_choropleth_map_regionale(
        monthly, "region", "returns", ax=axes[1], filter_regione=names,
        cmap="YlGnBu", breaks=[3, 4], labels="{returns:.1f}%",
        label_box=True, legend_label="Returns (%)", show_plot=False,
    )
    axes[1].set_title("Return rate")
    plt.gcf().savefig(output / "guide-labels.png", dpi=150, bbox_inches="tight")
    plt.close()

    hubs = pd.DataFrame({
        "site": list("ABCDE"),
        "lon": [11.25, 12.39, 13.52, 12.49, 14.21],
        "lat": [43.77, 43.11, 43.62, 41.90, 42.46],
        "staff": [40, 10, 20, 80, 20],
    })
    ax = plot_choropleth_map_regionale(
        monthly, "region", "January", filter_regione=names, labels=False,
        title="January deliveries and staff by site", cmap="YlGnBu",
        legend_label="Deliveries", fig_size=(7, 8), facecolor=False, show_plot=False,
    )
    plot_point_map(hubs, longitude_column="lon", latitude_column="lat",
                   size_column="staff", labels="{site} · {staff}", color="#df5b29",
                   ax=ax, overlay=True, show_plot=False)
    plt.gcf().savefig(output / "guide-overlay.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
