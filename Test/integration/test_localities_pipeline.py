"""Run with the full requirements and trusted local ISTAT snapshot."""
import pandas as pd
import pytest
from geo_ita.data import get_df_comuni
from geo_ita.data_enrichment import AddGeographicalInfo, GeoDataQuality, aggregate_point_by_distance
from geo_ita.src import config as cfg

def test_locality_pipeline(tmp_path):
    registry = get_df_comuni().set_index(cfg.TAG_COMUNE)
    path = tmp_path / "localities.csv"
    pd.DataFrame({"name": ["Borgo Test", "Borgo Test"],
                  "codice_comune": [registry.loc["Prato", cfg.TAG_CODICE_COMUNE],
                                    registry.loc["Milano", cfg.TAG_CODICE_COMUNE]]}).to_csv(path, index=False)
    df = pd.DataFrame({"city": ["Prato", "Milano", "Borgo Test", "Borgo Test", "Borgo Test", "Unknown"],
                       "province": ["PO", "MI", "PO", "MI", "FI", "PO"]})
    m = AddGeographicalInfo(df)
    m.set_comuni_tag("city")
    m.set_province_tag("province")
    m.run_simple_match()
    assert m.run_find_frazioni_local(path) == 2
    result = m.get_result()
    assert result[cfg.TAG_COMUNE].iloc[:4].tolist() == ["Prato", "Milano", "Prato", "Milano"]
    assert result[cfg.TAG_COMUNE].iloc[4:].isna().all()

def test_quality_valid_rows():
    q = GeoDataQuality(pd.DataFrame({"city": ["Prato", "Milano"], "province": ["PO", "MI"]}))
    q.set_comuni_tag("city")
    q.set_province_tag("province")
    q.start_check()
    assert q.get_results().empty

def test_distance_groups():
    points = pd.DataFrame({"lat": [43.88, 43.8801, 44.0], "lon": [11.1, 11.1001, 11.2]})
    result = aggregate_point_by_distance(points, 100, latitude_column="lat", longitude_column="lon")
    assert result.aggregation_code.iloc[0] == result.aggregation_code.iloc[1]
    assert result.aggregation_code.iloc[0] != result.aggregation_code.iloc[2]
