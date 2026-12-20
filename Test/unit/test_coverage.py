import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
from pyproj import Geod

from geo_ita.spatial import SpatialIndex, coverage


def points(xs):
    return pd.DataFrame({"lon": xs, "lat": [45.] * len(xs)})


def area():
    return gpd.GeoSeries([box(8.95, 44.95, 9.05, 45.05)], crs=4326)


@pytest.mark.parametrize("polars",[False, True])
def test_three_sources_no_double_count(polars):
    src = points([9, 9, 9, None])
    targets = points([9, 9.01, 9.08, None])
    targets["value"] = [5, 1, 4, 90]
    targets.index = [1]*4
    if polars:
        pl = pytest.importorskip("polars")
        src, targets = [pl.DataFrame(x.to_dict("list")) for x in (src, targets)]
    out = coverage(SpatialIndex(src), targets, radius=1000, weights="value")
    assert out.summary["coverage_pct"] == 60
    assert out.summary["covered_count"] == 2
    assert out.summary["overlap"] == 6 and out.summary["exclusive"] == 0
    assert out.summary["invalid_sources"] == out.summary["invalid_targets"] == 1
    assert list(out.by_source["shared"][:3]) == [6]*3
    assert list(out.by_target["source_count"][:3]) == [3,3,0]
    assert out.by_target["source_row"][0] == 0
    assert pd.isna(out.by_target["distance_m"][2])
    assert out.by_target["nearest_distance_m"][2] > 1000


def test_variable_radii_and_territory():
    src = points([9.,9.02,9.055])
    src["r"] = [1,2000,1000]
    out = coverage(src, points([9.001,9.049,9.08]), radius="r", territory=area())
    assert out.by_target.source_row.tolist()[:2] == [1,2]
    assert out.by_target.distance_m.iloc[0] > out.by_target.nearest_distance_m.iloc[0]
    assert out.summary["outside_targets"] == 1 and out.summary["coverage_pct"] == 100
    assert out.by_target.status.iloc[-1] == "outside"


def test_boundary():
    x,y,_ = Geod(ellps="WGS84").fwd(9.,45.,45.,500.)
    assert coverage(points([9]),pd.DataFrame({"lat":[y],"lon":[x]}),radius=500).summary["covered"] == 1


def test_no_sources_and_zero_weight():
    out = coverage(points([]),points([9]),radius=10)
    assert out.summary["covered"] == 0 and out.by_target.status.tolist()==["uncovered"]
    assert coverage(points([]),mode="area",radius=5,territory=area()).summary["coverage_pct"]==0
    assert coverage(points([9]),points([]),radius=0).summary["coverage_pct"] is None
    out = coverage(points([9]),points([9]).assign(w=0),radius=0,weights="w")
    assert out.summary["coverage_pct"] is None and out.summary["count_pct"]==100


def test_areas_duplicate_and_disjoint():
    r = coverage(points([9.,9.,9.,9.03]),radius=500,mode="area",territory=area().to_crs(3857),return_geometry=True)
    disk = np.pi*.5**2
    assert r.summary["covered"] == pytest.approx(2*disk,rel=.0002)
    assert r.summary["overlap"] == pytest.approx(disk,rel=.0002)
    assert r.summary["exclusive"] == pytest.approx(disk,rel=.0002)
    assert r.geometries.area_km2.sum() == pytest.approx(r.summary["total"])
    assert r.by_source.exclusive.sum() == pytest.approx(r.summary["exclusive"])


def test_partial_clipping():
    r = coverage(points([9.05]),radius=1000,mode="area",territory=area())
    assert r.summary["covered"] == pytest.approx(np.pi/2,rel=.002)
    assert r.summary["overlap"] == 0


def test_population_grid_and_no_double_count(tmp_path):
    grid=pd.DataFrame({"Lon":[9.,9.04,9.09],"Lat":[45.]*3,"Population":[1.2,2.4,8.]})
    out=coverage(points([9.,9.]),radius=500,mode="population",grid=grid,territory=area())
    assert out.summary["overlap"]==1.2
    assert out.summary["coverage_pct"]==pytest.approx(100/3)
    path=tmp_path/"hdx.zip"
    grid.columns=["longitude","latitude","ita_general_2020"]
    grid.to_csv(path,index=False)
    assert coverage(points([9.,9.]),radius=500,mode="population",grid=path,territory=area()).summary==out.summary


@pytest.mark.parametrize("bad",[-1,np.inf,np.nan])
def test_bad_values(bad):
    with pytest.raises(ValueError):
        coverage(points([9]),points([9]).assign(w=bad),radius=100,weights="w")
    with pytest.raises(ValueError):
        coverage(points([9]).assign(r=bad),points([9]),radius="r")
