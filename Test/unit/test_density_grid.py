"""No registry needed for coordinates and explicit polygons."""
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from geo_ita.batch import enrich
from geo_ita.plot import plot_density_map, plot_density_map_interactive, plot_point_map_interactive
from geo_ita.spatial import DensityGrid


@pytest.fixture
def grid_data():
    rows = pd.DataFrame(dict(lon=[11.,11.,11.01], lat=[44.,44.,44.01], orders=[3,5,7]))
    land = gpd.GeoSeries([box(10.98, 43.97, 11.02, 44.03)], crs=4326)
    return rows, land


def test_sample_duplicates_missing_and_outside(grid_data):
    rows, land = grid_data
    grid = DensityGrid(rows, territory=land, weights="orders", cell_m=100)
    sites = pd.DataFrame(dict(x=[11., 11.01, 11., None, 12., 10.99],
                              y=[44., 44.01, 44., 44., 44., 44.]), index=[4,4,0,1,3,7])
    result = enrich(sites, density=grid, xy=("x","y"))
    np.testing.assert_allclose(result.density, [8,7,8,np.nan,np.nan,0])
    assert result.index.equals(sites.index) and "density" not in sites
    assert grid.sample(rows.iloc[:0]).size == 0
    with pytest.raises(ValueError, match="density_column"):
        enrich(result, density=grid, xy=("x","y"))
    with pytest.raises(ValueError, match="calculation"):
        plot_density_map(grid, cell_m=200, show_plot=False)


def test_same_grid_for_both_maps_and_projected_queries(grid_data):
    rows, land = grid_data
    grid = DensityGrid(rows, territory=land, weights="orders", cell_m=100, sigma_m=250)
    projected = gpd.GeoDataFrame(rows, geometry=gpd.points_from_xy(rows.lon, rows.lat), crs=4326).to_crs(32632)
    np.testing.assert_allclose(grid.sample(rows), grid.sample(projected))
    ax = plot_density_map(grid, show_plot=False)
    np.testing.assert_allclose(ax.images[0].get_array(), grid.values)
    plt.close(ax.figure)
    p = plot_density_map_interactive(grid, show_plot=False)
    z = p.renderers[0].data_source.data["image"][0]
    valid = np.isfinite(z)
    np.testing.assert_allclose(z[valid], grid.values[valid])
    assert grid.sample(rows)[0] > 0


def test_density_polars(grid_data):
    pl = pytest.importorskip("polars")
    rows, land = grid_data
    grid = DensityGrid(pl.DataFrame(rows.to_dict("list")), territory=land, cell_m=100)
    sites = pl.DataFrame({"lon":[11.,12.,None], "lat":[44.]*3})
    assert enrich(sites, density=grid)["density"].to_list() == [2.,None,None]


def test_overlay_offline_and_export(grid_data, tmp_path, monkeypatch):
    from geo_ita.src import _data_enrichment
    def forbidden(*args, **kwargs):
        pytest.fail("A map with explicit territory must not need the registry")
    monkeypatch.setattr(_data_enrichment, "_get_shape_italia", forbidden)
    rows, land = grid_data
    grid = DensityGrid(rows, territory=land, cell_m=100)
    view = plot_density_map_interactive(grid, show_plot=False)
    dest = tmp_path / "view.html"
    out = plot_point_map_interactive(rows.assign(secret="unrelated-column"), ax=view,
          overlay=True, labels="orders", size_column="orders", info_dict={"orders":"Orders"},
          save_path=dest, show_plot=False)
    assert out is view
    assert "unrelated-column" not in dest.read_text(encoding="utf-8")
    points = out.select_one({"name":"sites"}).data_source.data
    assert len(points["x"]) == 3 and grid.x_edges[0] < points["x"][0] < grid.x_edges[-1]
    assert (points["diameter"][0]/points["diameter"][1])**2 == pytest.approx(3/5)


def test_static_overlay_never_needs_istat(grid_data, monkeypatch):
    from geo_ita.src import _data_enrichment
    from geo_ita.plot import plot_point_map
    def forbidden(*args, **kwargs):
        pytest.fail("Coordinates in degrees should not require ISTAT")
    monkeypatch.setattr(_data_enrichment, "_get_shape_italia", forbidden)
    rows, land = grid_data
    ax = plot_density_map(rows, territory=land, show_plot=False)
    sites = rows.rename(columns={"lon":"LONGITUDINE", "lat":"LATITUDINE"})
    plot_point_map(sites, ax=ax, overlay=True, show_plot=False)
    assert len(ax.collections[-1].get_offsets()) == len(sites)
    plt.close(ax.figure)
