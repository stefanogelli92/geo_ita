import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from geographiclib.geodesic import Geodesic
from geo_ita.src import _data_enrichment as api, _distances as metric


def point(distance, lat=43.8777, lon=11.1022, bearing=90):
    target = Geodesic.WGS84.Direct(lat, lon, bearing, distance)
    return target["lon2"], target["lat2"]


def frame(distances):
    return pd.DataFrame([point(d) for d in distances], columns=["lon", "lat"])


@pytest.mark.parametrize("lat,lon", [(38.1157,13.3615), (41.9028,12.4964), (43.8777,11.1022),
                                      (45.4642,9.19), (46.4983,11.3548), (40.3515,18.175)])
def test_thresholds(lat, lon, monkeypatch):
    cells = []
    for distance in (499.9, 500, 500.1):
        x, y = point(distance, lat, lon)
        cells.append((x, y, 1.6))
        df = pd.DataFrame({"lat":[lat,y], "lon":[lon,x]})
        assert api.aggregate_point_by_distance(df,500).aggregation_code.tolist() == [0,int(distance>500)]
    grid = pd.DataFrame(cells, columns=["Lon","Lat","Population"])
    monkeypatch.setattr(api,"get_high_resolution_population_density_df",lambda: grid)
    df = pd.DataFrame({"lat":[lat,lat,0,None], "lon":[lon,lon,0,lon]}, index=[4,4,0,4])
    result = api.get_population_nearby(df,500)
    assert result.population.iloc[:3].tolist() == [3,3,0]
    assert pd.isna(result.population.iloc[3])


def test_chain_and_blocks(monkeypatch):
    monkeypatch.setattr(metric, "_PAIR_LIMIT", 2)
    df = frame([0,900,450,0,3000])
    df.index = [2,2,2,3,1]
    df["key_mapping"] = range(5)
    result = api.aggregate_point_by_distance(df,500,output_column="g")
    assert result is df
    assert df.g.tolist() == [0,0,0,0,1]
    assert df.key_mapping.tolist() == list(range(5))
    assert df.index.tolist() == [2,2,2,3,1]
    assert api.aggregate_point_by_distance(df,0).aggregation_code.tolist() == [0,1,2,0,3]


def test_projection():
    df = frame([0,499.9,1000])
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon,df.lat),crs=4326).to_crs(32632)
    assert api.aggregate_point_by_distance(g,500).aggregation_code.tolist() == [0,0,1]
    xy = pd.DataFrame({"x":g.geometry.x,"y":g.geometry.y})
    assert api.aggregate_point_by_distance(xy,500,"y","x",input_crs=32632).aggregation_code.tolist() == [0,0,1]
    with pytest.raises(ValueError,match="conflicts"):
        api.aggregate_point_by_distance(g,500,input_crs=4326)


def test_invalid(monkeypatch):
    monkeypatch.setattr(api,"get_high_resolution_population_density_df",lambda: pytest.fail("grid requested"))
    df = pd.DataFrame({"lat":[np.nan,95,0], "lon":[0,0,np.inf]})
    assert api.aggregate_point_by_distance(df,1).aggregation_code.isna().all()
    assert api.get_population_nearby(df,50).population.isna().all()
    assert api.get_population_nearby(pd.DataFrame(),50).empty
    with pytest.raises(ValueError):
        api.get_population_nearby(df,49)
    with pytest.raises(ValueError):
        api.aggregate_point_by_distance(df,-1)


def test_population_blocks(monkeypatch):
    monkeypatch.setattr(metric,"_CELL_BLOCK",3)
    monkeypatch.setattr(metric,"_PAIR_LIMIT",2)
    grid = pd.DataFrame([(*point(200),.1)]*10 + [(*point(800),2.5)],
                        columns=["Lon","Lat","Population"])
    monkeypatch.setattr(api,"get_high_resolution_population_density_df",lambda: grid)
    assert api.get_population_nearby(frame([0,400,800]),500).population.tolist() == [1,3,2]
