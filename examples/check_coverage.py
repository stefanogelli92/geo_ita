"""Reproduce the coverage guide. Pass --grid hdx.zip to include HDX estimates."""
import argparse
from pathlib import Path

import pandas as pd
from geo_ita.spatial import SpatialIndex, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, help="Local population CSV or single-CSV ZIP")
    parser.add_argument("--map", type=Path, help="Optional output PNG or SVG")
    args = parser.parse_args()
    depots = pd.DataFrame({"lon": [9.190, 9.190], "lat": [45.480, 45.450]})
    stops = pd.DataFrame({"lon": [9.190, 9.191, 9.190, 9.190],
                          "lat": [45.479, 45.466, 45.451, 45.510],
                          "parcels": [6, 12, 4, 3]})
    result = coverage(depots, stops, radius=2000, weights="parcels")
    print(f"Stops served: {result.summary['count_pct']:.1f}%")
    print(f"Parcels served: {result.summary['coverage_pct']:.1f}%")

    sites = pd.DataFrame({"lon": [11.317, 11.374, 11.351], "lat": [44.502, 44.491, 44.473],
                          "range_m": [3000, 2500, 2000]})
    network = SpatialIndex(sites)
    options = dict(territory="Bologna", level="comune", radius="range_m")
    area = coverage(network, mode="area", return_geometry=True, **options)
    zones = area.geometries
    print(zones[["zone", "area_km2"]].round(2).to_string(index=False))
    print(f"Area served: {area.summary['coverage_pct']:.1f}%")
    if args.grid:
        people = coverage(network, mode="population", grid=args.grid, **options)
        print(f"Residents within reach: {people.summary['covered']:,.0f}")
        print(f"Residents in the grid: {people.summary['total']:,.0f}")
        pct = people.summary["coverage_pct"]
        print("Population unavailable" if pct is None else f"Population served: {pct:.1f}%")
    if args.map:
        import matplotlib.pyplot as plt
        from geo_ita.plot import plot_coverage

        ax = plot_coverage(area, sites=sites, title="Bologna | Service coverage",
                           save_path=args.map, show_plot=False)
        plt.close(ax.figure)


if __name__ == "__main__":
    main()
