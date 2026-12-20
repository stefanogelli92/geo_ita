import numpy as np
import pandas as pd
import pytest
from pyproj import Geod, Transformer
from geo_ita.spatial import SpatialIndex, nearest, within_distance, aggregate_nearby


@pytest.fixture
def frames():
    left = pd.DataFrame({"lon": [9., 10., None, 9.], "lat": [45.,45.,45.,45.]}, index=[8]*4)
    right = pd.DataFrame({"lon": [9.,9.,9.01, None], "lat": [45.]*4,
                          "amount": [10, None, 20, 40], "id": ["a","b","c","d"]})
    return left, right


@pytest.mark.parametrize("polars", [False, True])
def test_links(frames, polars):
    left, right = frames
    if polars:
        pl = pytest.importorskip("polars")
        left, right = (pl.DataFrame(x.to_dict("list")) for x in frames)
    idx = SpatialIndex(right)
    assert idx.invalid_count == 1
    result = nearest(left, idx, k=5, max_distance=1000)
    assert list(result["source_row"]) == [0,0,0,1,2,3,3,3]
    assert list(result["target_row"][:3]) == [0,1,2]
    assert list(result["status"][3:5]) == ["no_match", "invalid_source"]
    assert pd.isna(result["rank"][4])
    assert list(within_distance(left, idx, radius=0)["source_row"]) == [0,0,1,2,3,3]
    out = aggregate_nearby(left, idx, radius=[0,1000],
                           aggregation={"amount":["count","sum","mean","max","min"],"id":"count"})
    assert list(out["match_count"][:4]) == [2,3,0,0]
    assert list(out["amount_sum"][:3]) == [10,30,0]
    assert list(out["amount_count"][:3]) == [1,2,0]
    assert list(out["id_count"][:3]) == [2,3,0]
    assert out["amount_mean"][1] == 15
    assert pd.isna(out["amount_mean"][2]) and pd.isna(out["match_count"][4])
    assert list(aggregate_nearby(left, idx, radius=[0,1000], bands=True)["match_count"][:2]) == [2,1]


def test_empty(frames):
    left, right = frames
    for target in [right.iloc[:0],right.iloc[-1:]]:
        assert nearest(left,target).target_row.isna().all()
        assert aggregate_nearby(left,target,radius=1).match_count.sum() == 0
    assert nearest(left.iloc[:0], right).empty
    assert within_distance(left.iloc[:0],right,radius=1).empty


def test_projection_and_snapshot(frames):
    left, right = frames
    idx = SpatialIndex(right)
    right.loc[0,"amount"] = 99
    x,y = Transformer.from_crs(4326,3857,always_xy=True).transform(9,45)
    p = pd.DataFrame({"east":[x],"north":[y]})
    out = aggregate_nearby(p,idx,radius=0,source_xy=("east","north"),source_crs=3857,
                           aggregation={"amount":"sum"})
    assert out.amount_sum.iloc[0] == 10
    assert nearest(left,right.rename(columns={"lon":"a","lat":"b"}),target_xy=("a","b")).target_row.iloc[0]==0


@pytest.mark.parametrize("v", [-1, np.nan, np.inf, "100", True])
def test_bad_distance(frames,v):
    with pytest.raises(ValueError):
        within_distance(*frames,radius=v)


def test_options(frames):
    for k in [0,1.2,True]:
        with pytest.raises(ValueError):
            nearest(*frames,k=k)
    for radius in [[1,1],[2,1],[]]:
        with pytest.raises(ValueError):
            aggregate_nearby(*frames,radius=radius)
    with pytest.raises(ValueError):
        aggregate_nearby(*frames,radius=1,aggregation={"amount":"bogus"})


def test_against_all_pairs(monkeypatch):
    from geo_ita.src import _spatial_index
    monkeypatch.setattr(_spatial_index, "_PAIR_LIMIT", 15)
    g = Geod(ellps="WGS84")
    rng = np.random.default_rng(42)
    a = rng.uniform([-180,-89],[180,89],(37,2))
    b = rng.uniform([-180,-89],[180,89],(101,2))
    a[0], b[0] = [179.999,0],[-179.999,0]
    left,right = [pd.DataFrame(arr,columns=["lon","lat"]) for arr in (a,b)]
    distances = g.inv(*np.repeat(a,len(b),axis=0).T,*np.tile(b,(len(a),1)).T)[2].reshape(len(a),len(b))
    result = nearest(left,right,k=4)
    np.testing.assert_array_equal(result.target_row.to_numpy(dtype=int).reshape(-1,4),distances.argsort()[:,:4])
    np.testing.assert_allclose(result.distance_m.to_numpy().reshape(-1,4),np.sort(distances)[:,:4])
    limit = distances[0,0]
    assert within_distance(left,right,radius=limit).target_row.iloc[0] == 0
    np.testing.assert_array_equal(aggregate_nearby(left,right,radius=7e6).match_count.to_numpy(),
                                  (distances<=7e6).sum(axis=1))


def test_mixed_engines_and_null_values(frames):
    pl = pytest.importorskip("polars")
    left, right = frames
    sites = pl.DataFrame({"longitude": [9., 10.], "latitude": [45., None]})
    assert isinstance(nearest(left, sites), pd.DataFrame)
    assert aggregate_nearby(sites, right, radius=1, aggregation={"amount":"mean"})["amount_mean"].to_list() == [10.,None]
    assert nearest(sites.head(0), right).columns == ["source_row","target_row","distance_m","rank","status"]


def test_cutoff_and_different_column_names():
    g = Geod(ellps="WGS84")
    x, y, _ = g.fwd(12., 42., 15., 500)
    left = pd.DataFrame({"x":[12.],"y":[42.]})
    right = pd.DataFrame({"lon":[x],"lat":[y]})
    assert nearest(left,right,source_xy=("x","y"),max_distance=500).status.iloc[0] == "matched"
    assert nearest(left,right,source_xy=("x","y"),max_distance=499.99).status.iloc[0] == "no_match"
    assert aggregate_nearby(left,right,source_xy=("x","y"),radius=[500,501],bands=True).match_count.tolist()==[1,0]
