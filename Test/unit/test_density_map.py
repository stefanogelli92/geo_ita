import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
from geo_ita.plot import plot_density_map, plot_coverage, plot_point_map
from geo_ita.spatial import coverage


@pytest.fixture
def sample():
    frame = pd.DataFrame(dict(lon=[11.,11.,11.01,13.], lat=[44.,44.,44.01,42.],
                              w=[3,5,7,9], other=[None]*4))
    boundary = gpd.GeoSeries([box(10.98,43.97,11,44.03),box(11,43.97,11.02,44.03)],crs=4326)
    yield frame,boundary
    plt.close("all")


def test_counts_weights_and_overlay(sample,tmp_path):
    df,land=sample
    fig,axes=plt.subplots(1,2)
    for ax,weight,total in zip(axes,[None,"w"],[3,15]):
        assert ax is plot_density_map(df,weights=weight,territory=land,ax=ax,cell_m=500,show_plot=False)
        assert ax.images[0].get_array().sum()==total
        assert ax.images[0].get_clip_path() is not None
        limits=ax.get_xlim()
        plot_point_map(df,longitude_column="lon",latitude_column="lat",ax=ax,overlay=True,show_plot=False)
        assert ax.get_xlim()==limits
    fig.savefig(tmp_path/"out.png")
    assert (tmp_path/"out.png").stat().st_size>500
    assert df.other.isna().all()


def test_metric_geometry(sample):
    df,land=sample
    points=gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df.lon,df.lat),crs=4326).to_crs(32632)
    ax=plot_density_map(points,territory=land,color_column="w",log_scale=True,show_plot=False)
    assert ax.images[0].get_array().sum()==15
    vals=points.assign(x=points.geometry.x,y=points.geometry.y).drop(columns="geometry")
    ax=plot_density_map(vals,longitude_column="x",latitude_column="y",input_crs=32632,
                        territory=land,weights="w",show_plot=False)
    assert ax.images[0].get_array().sum()==15


def test_smooth_and_invalid_coords(sample):
    df,land=sample
    df.loc[2,"lon"]=None
    with pytest.warns(UserWarning,match="invalid coordinates"):
        ax=plot_density_map(df,method="smooth",sigma_m=200,cell_m=100,weights="w",
                            territory=land,show_plot=False)
    z=ax.images[0].get_array()
    assert np.count_nonzero(z)>1
    assert z.sum()*.01==pytest.approx(8.)


def test_polars(sample):
    pl=pytest.importorskip("polars")
    df,land=sample
    ax=plot_density_map(pl.DataFrame(df.to_dict("list")),weights="w",territory=land,show_plot=False)
    assert ax.images[0].get_array().sum()==15


@pytest.mark.parametrize("opts",[{"method":"unknown"},{"cell_m":0},{"cell_m":.01},
    {"method":"grid","sigma_m":20},{"weights":"bad"},{"sigma_m":-1},
    {"weights":"w","color_column":"w"},{"vmax":2,"vmin":4},{"filter_comune":"Roma"}])
def test_bad_options(sample,opts):
    df,land=sample
    with pytest.raises(ValueError):
        plot_density_map(df,territory=land,show_plot=False,**opts)


def test_coverage(sample):
    df,land=sample
    with pytest.raises(ValueError,match="return_geometry"):
        plot_coverage(coverage(df,df,radius=50))
    result=coverage(df.head(1),territory=land,radius=500,mode="area",return_geometry=True)
    ax=plot_coverage(result,sites=df.head(1),show_plot=False)
    assert len(ax.collections[-1].get_offsets())==1
    assert len(ax.get_legend().texts)==3
