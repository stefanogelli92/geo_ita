import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box
from geo_ita.batch import enrich, check_quality
from geo_ita.postal import PostalIndex


def reference():
    return PostalIndex(pd.DataFrame({"cap": ["59100", "20121"], "codice_comune": [100005, 15146]}))


def test_veto():
    data = pd.DataFrame({"city": ["Pratoo"]*3, "zip": ["59100", "20121", "59100"]}, index=[7, 7, 1])
    out = check_quality(data, comune="city", cap="zip", reference=reference())
    assert out.index.equals(data.index)
    assert out.solved.tolist() == [True, False, True]
    assert out.cap_veto.tolist() == [False, True, False]
    assert pd.isna(out.denominazione_comune_correction.iloc[1])
    assert out.cap_rejected_proposal.iloc[1] == "prato"
    assert list(data) == ["city", "zip"]


@pytest.mark.parametrize("polars", [False, True])
def test_points(polars):
    raw = {"x": [11.097, 11.097], "y": [43.881, 43.881], "zip": ["59100", "20121"]}
    data = pytest.importorskip("polars").DataFrame(raw) if polars else pd.DataFrame(raw)
    zones = gpd.GeoDataFrame({"cap": ["59100"]}, geometry=[box(11, 43, 12, 44)], crs=4326)
    out = check_quality(data, longitude="x", latitude="y", cap="zip",
                        reference=reference(), boundaries=zones.to_crs(3857))
    assert list(out["cap_zone_status"]) == list(out["cap_point_status"]) == ["compatible", "conflict"]
    assert list(out["check"]) == [False, True]


def test_batch_parity():
    pl = pytest.importorskip("polars")
    raw = {"city": ["Prato", "Milano", None, "Prato"], "prov": ["PO", "MI", "MI", "PO"],
           "zip": ["59100", "59100", None, "59100"], "id": [9, 3, 7, 1], "nested": [[1], [2], [], [4]]}
    for func, options, cols in [
        (enrich, {"diagnostics": True}, ["match_status", "codice_comune"]),
        (check_quality, {"cap": "zip", "reference": reference()}, ["cap_status", "check", "solved"])]:
        expected = func(pd.DataFrame(raw), comune="city", provincia="prov", **options)
        result = func(pl.DataFrame(raw), comune="city", provincia="prov", **options)
        assert result.select(list(raw)).to_dict(as_series=False) == raw
        for c in cols:
            assert result[c].to_list() == expected[c].astype(object).where(expected[c].notna(), None).tolist()


def test_offline_default_and_opt_out(tmp_path, monkeypatch):
    from geo_ita.src import _postal_update as u
    monkeypatch.setattr(u, "LOCAL", tmp_path / "not-installed.zip")
    data = pd.DataFrame({"city": ["Pratoo", "Pratoo", "Roma"], "zip": ["59100", "20121", "00184"]})
    before = check_quality(data, comune="city")
    checked = check_quality(data, comune="city", cap="zip")
    assert "cap_status" not in before
    assert before.solved.tolist() == [True, True, False]
    assert checked.solved.tolist() == [True, False, False]
    assert checked.check.tolist() == [True, True, False]
    assert checked.cap_veto.tolist() == [False, True, False]
    assert checked.cap_status.tolist() == ["compatible", "conflict", "compatible"]
    assert checked.city.equals(data.city)
