"""Optional checks against the recovered local ISTAT snapshot; no network."""
from pathlib import Path
import geopandas as gpd
import pandas as pd
import pytest
from geo_ita.src import config as cfg
from tools.build_localities import build_index

DATA = Path(__file__).resolve().parents[2] / "geo_ita/data_sources"

@pytest.fixture(scope="module")
def municipalities():
    path = DATA / "df_comuni.pkl"
    if not path.is_file():
        pytest.skip("Local ISTAT snapshot not available")
    frame = pd.read_pickle(path)
    return gpd.GeoDataFrame(frame, geometry="geometry", crs=cfg.SHAPE_CRS)

def test_registry_snapshot(municipalities):
    assert municipalities.codice_comune.is_unique
    assert len(municipalities) > 7000
    assert municipalities.geometry.notna().all()
    assert municipalities.crs.to_epsg() == 32632

def test_locality_join_real_municipalities(municipalities):
    cities = municipalities[municipalities.denominazione_comune.isin(["Prato", "Firenze", "Roma", "Milano"])]
    assert len(cities) == 4
    points = gpd.GeoDataFrame({"name": ["fixture " + name for name in cities.denominazione_comune]},
                              geometry=cities.geometry.representative_point().tolist(), crs=municipalities.crs)
    result = build_index(points.to_crs(4326), municipalities)
    expected = dict(zip(points.name, cities.codice_comune))
    assert dict(zip(result.name, result.codice_comune)) == expected
