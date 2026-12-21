"""Run python -m examples.interactive_maps to write two offline maps."""
import pandas as pd
from geo_ita.batch import enrich
from geo_ita.spatial import DensityGrid
from geo_ita.plot import (plot_choropleth_map_regionale_interactive,
                          plot_point_map_interactive, plot_density_map_interactive)
from .density_map import sample_customers


def main():
    monthly = pd.DataFrame({
        "region": ["Toscana", "Umbria", "Marche", "Lazio", "Abruzzo"],
        "January": [820, 240, 460, 960, 350], "returns": [2.4, 5., 3.8, 1.9, 3.1],
    })
    hubs = pd.DataFrame({
        "site": list("ABCDE"), "lon": [11.25, 12.39, 13.52, 12.49, 14.21],
        "lat": [43.77, 43.11, 43.62, 41.90, 42.46], "staff": [40, 10, 20, 80, 20],
    })
    view = plot_choropleth_map_regionale_interactive(
        monthly, "region", {"January": "Deliveries", "returns": "Returns (%)"},
        filter_regione=monthly.region.tolist(), title="January · regional performance",
        fig_size=(540, 540), show_plot=False)
    plot_point_map_interactive(hubs, ax=view, overlay=True, size_column="staff", labels="site",
                               info_dict={"site":"Hub", "staff":"Staff"}, layer_name="Hubs",
                               save_path="deliveries.html", show_plot=False)

    grid = DensityGrid(sample_customers(), weights="orders", territory="Bologna",
                       cell_m=100, sigma_m=600)
    sites = pd.DataFrame({"site": ["West", "Central", "East"],
                          "lon": [11.288, 11.345, 11.403], "lat": [44.532, 44.502, 44.479]})
    scored = enrich(sites, density=grid, density_column="orders_km2")
    scored["orders_km2"] = scored.orders_km2.round(1)
    print(scored.to_string(index=False))
    view = plot_density_map_interactive(grid, title="Bologna · monthly orders per km²",
                                        legend_label="Orders / km²", show_plot=False)
    plot_point_map_interactive(scored, ax=view, overlay=True, labels="site",
                               info_dict={"site":"Candidate", "orders_km2":"At site · orders / km²"},
                               layer_name="Candidate sites", table=True,
                               save_path="density.html", show_plot=False)


if __name__ == "__main__":
    main()
