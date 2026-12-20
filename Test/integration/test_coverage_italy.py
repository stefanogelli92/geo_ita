import pandas as pd
import pytest
from geo_ita.spatial import coverage, SpatialIndex


def test_bologna_network():
    sites = pd.DataFrame({"lon":[11.317,11.374,11.351], "lat":[44.502,44.491,44.473],
                          "r":[3000,2500,2000]})
    idx = SpatialIndex(sites)
    base = coverage(idx, radius="r", mode="area", territory="Bologna")
    precise = coverage(idx, radius="r", mode="area", territory="037006", vertices=1440)
    assert 0 < base.summary["exclusive"] < base.summary["covered"] < base.summary["total"]
    assert base.summary["covered"] == pytest.approx(precise.summary["covered"],rel=.0002)
    region = coverage(idx, sites, radius="r", territory="Emilia-Romagna", level="regione")
    assert region.summary["covered_count"] == 3


def test_province_and_optional_grid(monkeypatch):
    from geo_ita import data
    sample = pd.DataFrame({"Lon":[12.49,9.19],"Lat":[41.90,45.46],"Population":[15,20]})
    monkeypatch.setattr(data,"get_high_resolution_population_density_df",lambda:sample)
    result = coverage(pd.DataFrame({"lon":[12.49],"lat":[41.90]}), mode="population",
                      territory="RM",level="provincia",radius=1000)
    assert result.summary["covered"] == result.summary["total"] == 15
