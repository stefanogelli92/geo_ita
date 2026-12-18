from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

from geo_ita.src import config as cfg
from geo_ita.src.utils import GeoLevel, CodeLevel
from geo_ita.src._localities import LocalityIndex, apply_locality_matches
from tools.build_localities import build_index


@pytest.fixture
def index(tmp_path):
    p = tmp_path / "localities.csv"
    p.write_text("name,codice_comune\nBorgo Alto,001001\nBorgo Alto,002001\n"
                 "Città Nuova,001001\nCitta Nuova,001001\nVecchio Borgo,999999\n"
                 "Borgo Misto,001001\nBorgo Misto,999999\n", encoding="utf-8")
    return LocalityIndex(p)


def matcher(rows, province=False, region=False):
    df = pd.DataFrame(rows)
    registry = pd.DataFrame({
        "match": ["comune a", "comune b"],
        cfg.TAG_CODICE_COMUNE: [1001, 2001],
        cfg.TAG_SIGLA: ["AA", "BB"],
        cfg.TAG_REGIONE: ["Regione A", "Regione B"],
    })
    detail = {GeoLevel.COMUNE: ("city", CodeLevel.DENOMINATION)}
    if province:
        detail[GeoLevel.PROVINCIA] = ("province", CodeLevel.SIGLA)
    if region:
        detail[GeoLevel.REGIONE] = ("region", CodeLevel.DENOMINATION)
    df["match"] = df.city
    m = SimpleNamespace(df=df, not_match=df.copy(), istat_registry=registry,
                        MATCH_COLUMN="match", detail_level=detail)
    def refresh(values):
        m.not_match = m.df[~m.df.match.isin(values)]
    m._check_non_match = refresh
    return m


def test_unique_and_alias_dedup(index):
    m = matcher({"city": ["Città Nuova", "Unknown"]})
    assert apply_locality_matches(m, index) == 1
    assert m.df.match.tolist() == ["comune a", "Unknown"]
    assert m.not_match.city.tolist() == ["Unknown"]


def test_homonyms_without_context(index):
    m = matcher({"city": ["Borgo Alto", "Vecchio Borgo", "Borgo Misto"]})
    assert apply_locality_matches(m, index) == 0


def test_homonyms_with_province(index):
    m = matcher({"city": ["Borgo Alto"] * 4,
                 "province": ["AA", "BB", "XX", None]}, province=True)
    assert apply_locality_matches(m, index) == 2
    assert m.df.match.tolist() == ["comune a", "comune b", "Borgo Alto", "Borgo Alto"]


def test_conflicting_context(index):
    m = matcher({"city": ["Borgo Alto"], "province": ["AA"],
                 "region": ["Regione B"]}, province=True, region=True)
    assert apply_locality_matches(m, index) == 0


def test_unique_name_wrong_province(index):
    m = matcher({"city": ["Città Nuova"], "province": ["BB"]}, province=True)
    assert apply_locality_matches(m, index) == 0


def test_ambiguous_registry_key(index):
    m = matcher({"city": ["Città Nuova"]})
    m.istat_registry["match"] = ["same", "same"]
    assert apply_locality_matches(m, index) == 0


def test_builder_spatial_join():
    boundaries = gpd.GeoDataFrame({"codice_comune": [1001, 2001]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs=4326)
    points = gpd.GeoDataFrame({"name": ["Borgo", "Borgo", "Border", "Outside"]},
        geometry=[Point(.5, .5), Point(1.5, .5), Point(1, .5), Point(3, 3)], crs=4326)
    result = build_index(points, boundaries)
    assert result.name.tolist() == ["Borgo", "Borgo"]
    assert result.codice_comune.tolist() == [1001, 2001]


def test_builder_overlapping_polygons():
    boundaries = gpd.GeoDataFrame({"codice_comune": [1001, 2001]},
        geometry=[box(0, 0, 2, 2), box(1, 1, 3, 3)], crs=4326)
    points = gpd.GeoDataFrame({"name": ["Ambiguous"]}, geometry=[Point(1.5, 1.5)], crs=4326)
    assert build_index(points, boundaries).empty
