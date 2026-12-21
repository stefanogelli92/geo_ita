"""Run by absolute file path with a fresh interpreter after installing a wheel."""
from importlib.metadata import version
import os
from pathlib import Path
import socket
import tempfile


def offline(*args, **kwargs):
    raise AssertionError("Network requested during offline test")


def main():
    with tempfile.TemporaryDirectory() as work:
        os.environ["GEO_ITA_HOME"] = work
        socket.socket.connect = socket.create_connection = socket.getaddrinfo = offline
        import geo_ita
        import geo_ita.plot
        import pandas as pd
        from geo_ita.data import get_df_comuni, get_df_province, get_df_regioni, validate_data_istat
        from geo_ita.data_enrichment import AddGeographicalInfo
        from geo_ita.src.definition import BUNDLE
        if Path(geo_ita.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "geo_ita":
            raise RuntimeError("Run from outside the source tree against an installed wheel")
        assert (BUNDLE / "istat_snapshot.json").exists()
        cities = get_df_comuni()
        report = validate_data_istat()
        for level, frame in (("comuni", cities), ("province", get_df_province()), ("regioni", get_df_regioni())):
            assert len(frame) == report[level]
            assert frame.popolazione.sum() == report["population"]
            assert frame.geometry.notna().all()
        matcher = AddGeographicalInfo(pd.DataFrame({"city": ["Lecce", "Milano"]}))
        matcher.set_comuni_tag("city")
        matcher.run_simple_match()
        assert matcher.get_result().codice_comune.astype(int).tolist() == [75035, 15146]
        from geo_ita.batch import check_quality
        checked = check_quality(pd.DataFrame({"city": ["Leccee", "Leccee", "Roma"],
                                              "zip": ["73100", "20121", "00184"]}), comune="city", cap="zip")
        assert checked.cap_status.tolist() == ["compatible", "conflict", "compatible"]
        assert checked.cap_veto.tolist() == [False, True, False]
        from geo_ita.spatial import SpatialIndex, nearest, aggregate_nearby
        points = pd.DataFrame({"lon": [12.49, 9.19], "lat": [41.90, 45.46]})
        index = SpatialIndex(points)
        assert nearest(points, index).target_row.tolist() == [0, 1]
        assert aggregate_nearby(points, index, radius=100).match_count.tolist() == [1, 1]
        from geo_ita.spatial import coverage
        assert coverage(index, points, radius=100).summary["covered_count"] == 2
        area = coverage(points, mode="area", territory="Roma", radius=500, return_geometry=True)
        from geo_ita.plot import plot_density_map, plot_coverage
        import matplotlib.pyplot as plt
        from geo_ita.spatial import DensityGrid
        from geo_ita.batch import enrich
        from geo_ita.plot import plot_density_map_interactive, plot_point_map_interactive
        grid = DensityGrid(points, territory="Roma", cell_m=1000)
        sampled = enrich(points, density=grid)
        assert sampled.density.iloc[0] == 1 and pd.isna(sampled.density.iloc[1])
        view = plot_density_map_interactive(grid, show_plot=False)
        dest = Path(work) / "sites.html"
        plot_point_map_interactive(sampled, ax=view, overlay=True, save_path=dest, show_plot=False)
        assert dest.is_file()
        ax = plot_density_map(grid, show_plot=False)
        assert ax.images[0].get_array().sum() == 1
        plt.close(ax.figure)
        ax = plot_coverage(area, sites=points, show_plot=False)
        plt.close(ax.figure)
        assert 0 < area.summary["coverage_pct"] < 100
        print(version("geo-ita"), report)


if __name__ == "__main__":
    main()
