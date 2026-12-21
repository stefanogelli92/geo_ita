"""Generate the comparison in docs/maps.md from the repository root."""
# Example
import pandas as pd
import matplotlib.pyplot as plt
from geo_ita.plot import plot_point_map

sites = pd.DataFrame({
    "lon": [9.07,9.12,9.18,9.20,9.24,9.27,9.31,9.34,9.40,9.47,9.53,9.67],
    "lat": [45.51,45.46,45.52,45.47,45.50,45.43,45.49,45.56,45.54,45.44,45.57,45.69],
    "site": list("ABCDEFGHIJKL"),
    "orders": [82,55,96,39,73,28,40,61,23,63,46,87],
})
for mode in ["fixed", "move"]:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=110)
    fig.subplots_adjust(left=.03, right=.97, top=.97, bottom=.08)
    plot_point_map(sites, longitude_column="lon", latitude_column="lat",
                   filter_regione="Lombardia", color="#006c76", marker_size=55,
                   labels="Site {site} · {orders}", label_priority="orders",
                   label_layout=mode, ax=ax, show_plot=False)
    fig.savefig(f"docs/assets/guide-{mode}.png")
    plt.show()
    plt.close(fig)
