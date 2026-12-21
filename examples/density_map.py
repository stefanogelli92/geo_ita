"""Generate the README density figures with python -m examples.density_map."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geo_ita.plot import plot_density_map


def sample_customers():
    """Simulated customer locations in Bologna, with monthly delivery counts."""
    rng = np.random.default_rng(42)
    groups = []
    for lon, lat, count, mean in [(11.345, 44.502, 540, 2), (11.288, 44.532, 175, 10),
                                  (11.403, 44.479, 245, 4), (11.365, 44.531, 170, 3)]:
        groups.append(pd.DataFrame({
            "lon": rng.normal(lon, .013, count),
            "lat": rng.normal(lat, .008, count),
            "orders": 1 + rng.poisson(mean - 1, count),
        }))
    return pd.concat(groups, ignore_index=True)


def main():
    customers = sample_customers()
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    plot_density_map(customers, territory="Bologna", cell_m=500, ax=axes[0],
                     title="Customers per 500 m cell", legend_label="Customers", show_plot=False)
    plot_density_map(customers, territory="Bologna", weights="orders", method="smooth",
                     cell_m=100, sigma_m=600, ax=axes[1], title="Delivery intensity",
                     legend_label="Estimated orders per km²", show_plot=False)
    output = Path(__file__).resolve().parents[1] / "docs" / "assets"
    output.mkdir(exist_ok=True, parents=True)
    fig.savefig(output / "guide-density.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
