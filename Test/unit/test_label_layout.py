from itertools import combinations

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import Point, box

from geo_ita.plot import plot_map, plot_point_map
from geo_ita.src._plot import _filter_data
from geo_ita.src.utils import GeoLevel


@pytest.fixture
def base():
    yield gpd.GeoDataFrame({"v":[1]}, geometry=[box(0,0,10,10)],crs=4326)
    plt.close("all")


def points():
    return gpd.GeoDataFrame({"name":list("ABCDEFGH"),"score":range(8)},
                geometry=[Point(5+i/100,5) for i in range(8)], crs=4326)


def measure(ax):
    ax.figure.canvas.draw()
    visible = [t for t in ax.texts if t.get_visible()]
    boxes = [t.get_window_extent() for t in visible]
    collisions = sum(int(a.overlaps(b))
                     for a,b in combinations(boxes,2))
    return visible, collisions


@pytest.mark.parametrize("layout",["move","hide","auto","outside","fixed"])
def test_layout(base,layout):
    ax = plot_map(base,"v",show_plot=False)
    plot_point_map(points(),ax=ax,overlay=True,labels="name",label_priority="score",
                   label_layout=layout,show_plot=False)
    visible,n = measure(ax)
    assert len(ax.texts)==8
    assert len(ax.collections[-1].get_offsets())==8
    if layout=="fixed":
        assert n>0
    else:
        assert n==0 and visible
    if layout=="hide":
        assert [t.get_text() for t in visible]==["H"]
    if layout=="move":
        assert len(visible)>1


def test_resize_overlay_save(base,tmp_path):
    fig,ax=plt.subplots(figsize=(3,3))
    plot_map(base,"v",ax=ax,labels=True,show_plot=False)
    plot_point_map(points(),ax=ax,overlay=True,labels="Site {name}",show_plot=False)
    small,n=measure(ax)
    assert n==0
    fig.set_size_inches(9,8)
    large,n=measure(ax)
    assert n==0 and len(large)>=len(small)
    before=[t.get_position() for t in large]
    assert [t.get_position() for t in measure(ax)[0]]==before
    for ext in ("svg","png","pdf"):
        path=tmp_path/f"map.{ext}"
        fig.savefig(path,dpi=180,bbox_inches="tight")
        assert path.stat().st_size>500
    assert len(ax.texts)==9


def test_invalid_layout(base):
    with pytest.raises(ValueError,match="label_layout"):
        plot_map(base,"v",labels=True,label_layout="oops",show_plot=False)
    with pytest.raises(ValueError,match="priority"):
        plot_map(base,"v",labels=True,label_priority="missing",show_plot=False)


@pytest.mark.parametrize("codes",[[9,10],["09","10"],[9.,10.]])
def test_numeric_filter(codes):
    import pandas as pd
    data=pd.DataFrame({"codice_regione":[9,10,12]})
    assert _filter_data(data,codes,GeoLevel.REGIONE).codice_regione.tolist()==[9,10]


def test_dense_map():
    n=405
    data=gpd.GeoDataFrame({"idx":np.arange(n)},geometry=[box(i%27,i//27,i%27+.9,i//27+.9) for i in range(n)],crs=32632)
    ax=plot_map(data,"idx",labels=True,show_plot=False)
    visible,overlaps=measure(ax)
    assert visible and not overlaps
    plt.close(ax.figure)
