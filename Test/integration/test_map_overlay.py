import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from pyproj import Transformer
from geo_ita.plot import (plot_point_map, plot_choropleth_map_regionale,
                          plot_choropleth_map_provinciale, plot_choropleth_map_comunale)


@pytest.mark.parametrize("fn,key,name",[
    (plot_choropleth_map_regionale,"filter_regione","Emilia-Romagna"),
    (plot_choropleth_map_provinciale,"filter_provincia","Bologna"),
    (plot_choropleth_map_comunale,"filter_comune","Bologna")])
def test_administrative_overlay(fn,key,name):
    ax=fn(pd.DataFrame({"area":[name],"value":[10]}),"area","value",
          **{key:name},show_plot=False,labels=False)
    polygon=ax.collections[0]
    limits=ax.get_xlim(),ax.get_ylim()
    point=pd.DataFrame({"x":[11.342],"y":[44.494]})
    out=plot_point_map(point,longitude_column="x",latitude_column="y",ax=ax,
                       overlay=True,show_plot=False)
    assert ax is out and polygon is ax.collections[0]
    assert limits==(ax.get_xlim(),ax.get_ylim())
    pos=ax.collections[-1].get_offsets()[0]
    expected=Transformer.from_crs(4326,ax._geo_ita_crs,always_xy=True).transform(11.342,44.494)
    np.testing.assert_allclose(pos,expected)
    assert any(p.contains_point(pos) for p in polygon.get_paths())
    ax.figure.canvas.draw()
    plt.close(ax.figure)
