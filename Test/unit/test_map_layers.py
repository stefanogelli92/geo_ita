import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import pytest
import numpy as np
from shapely.geometry import box, Point
from geo_ita.plot import plot_map, plot_point_map


@pytest.fixture
def areas():
    data = gpd.GeoDataFrame({"v": [0., 3., 4., None], "name": list("ABCD")},
                           geometry=[box(i, 0, i+1, 1) for i in range(4)], crs=4326)
    yield data
    plt.close("all")


def test_labels_and_limits(areas):
    ax = plot_map(areas, "v", labels="{name}\n{v:.1f}%", vmin=0, vmax=4, show_plot=False)
    assert [t.get_text() for t in ax.texts] == ["A\n0.0%", "B\n3.0%", "C\n4.0%"]
    assert ax.texts[0].get_color() == "black"
    assert ax.texts[-1].get_color() == "white"
    assert ax.collections[0].get_clim() == (0, 4)
    assert areas.v.isna().sum() == 1


def test_bins_and_boxes(areas):
    ax = plot_map(areas, "v", labels=["name","v"], label_box=True, breaks=[3,4], show_plot=False)
    assert ax.texts[0].get_text() == "A\n0"
    assert ax.texts[0].get_bbox_patch()
    assert list(ax.collections[0].norm([0,3,4])) == [0,1,2]
    assert ax.legend_.texts[-1].get_text() == "No data"


@pytest.mark.parametrize("opts", [dict(labels="missing"), dict(labels="{bad}"),
                                   dict(breaks=[3,3]), dict(breaks=[]), dict(breaks=[np.nan]),
                                   dict(vmin=5, vmax=3), dict(vmax=3, breaks=[2])])
def test_bad_options(areas, opts):
    with pytest.raises(ValueError):
        plot_map(areas, "v", show_plot=False, **opts)


def test_overlay(areas, tmp_path):
    pts = gpd.GeoDataFrame({"n":[1,4], "team":["a","b"]},
                           geometry=[Point(.5,.5),Point(1.5,.5)],crs=4326).to_crs(3857)
    ax = plot_map(areas, "v", show_plot=False)
    limits = ax.get_xlim(), ax.get_ylim()
    plt.figure()
    path = tmp_path / "overlay.png"
    out = plot_point_map(pts, size_column="n", overlay=True, ax=ax, labels=True,
                         save_path=path, show_plot=False)
    assert out is ax and path.stat().st_size
    assert (ax.get_xlim(),ax.get_ylim()) == limits
    np.testing.assert_allclose(ax.collections[-1].get_offsets(), [[.5,.5],[1.5,.5]])
    assert list(ax.collections[-1].get_sizes()) == [150,600]
    assert [t.get_text() for t in ax.texts] == ["1","4"]
    assert pts.crs.to_epsg() == 3857
    plot_point_map(pts, size_column="n", color_column="team", ax=ax, overlay=True, show_plot=False)
    assert [c.get_sizes()[0] for c in ax.collections[-2:]] == [150,600]


def test_overlay_requires_crs(areas):
    ax = plot_map(areas.set_crs(None,allow_override=True), "v", show_plot=False)
    with pytest.raises(ValueError,match="CRS"):
        plot_point_map(areas, overlay=True, ax=ax, show_plot=False)


@pytest.mark.parametrize("v", [-1, np.inf, np.nan, 0])
def test_bad_sizes(areas, v):
    pts = gpd.GeoDataFrame({"n":[v]},geometry=[Point(.5,.5)],crs=4326)
    ax = plot_map(areas, "v", show_plot=False)
    with pytest.raises(ValueError,match="sizes"):
        plot_point_map(pts, overlay=True, size_column="n", ax=ax, show_plot=False)
