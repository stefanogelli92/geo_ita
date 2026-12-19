"""Regression cases for contextual, ambiguity-safe geographical matching."""
import pandas as pd
import pytest
from geo_ita.data_enrichment import AddGeographicalInfo, GeoDataQuality, get_geo_info_from_comune
from geo_ita.src import config as cfg


def match(rows, province=False, region=False):
    df = pd.DataFrame(rows)
    m = AddGeographicalInfo(df)
    m.set_comuni_tag("city")
    if province:
        m.set_province_tag("province")
    if region:
        m.set_regioni_tag("region")
    m.run_simple_match()
    return m


def test_pharmacy_cases_and_normalization():
    m = match({"city": ["PATERNO'", "Paterno", "Paternò", "CALLIANO", "Calliano", "NONE"],
               "province": [" CT ", "PZ", "CT", "AT", "TN", "TO"]}, province=True)
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].tolist() == [87033, 76100, 87033, 5014, 22035, 1168]
    assert m.get_n_not_matched() == 0


def test_normalized_homonyms_without_context_are_not_guessed():
    m = match({"city": ["Paterno", "PATERNO'"]})
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].isna().all()
    assert m.get_n_not_matched() == 1


def test_context_conflicts_and_missing_context():
    m = match({"city": ["Milano", "Prato", "Prato", "Prato", "Prato", "Prato"],
               "province": ["RM", "PO", "PO", "-", "XX", "PO"],
               "region": ["Lombardia", "Lombardia", "Toscana", "Toscana", "Toscana", None]},
              province=True, region=True)
    result = m.get_result()[cfg.TAG_CODICE_COMUNE]
    assert result.iloc[[0,1,4]].isna().all()
    assert result.iloc[[2,3,5]].tolist() == [100005] * 3


def test_code_with_conflicting_context():
    m = match({"city": ["087033", "087033", "092009", "092009"],
               "province": ["CT", "PZ", "CA", "MI"]}, province=True)
    result = m.get_result()[cfg.TAG_CODICE_COMUNE]
    assert result.iloc[[0,2]].tolist() == [87033, 118006]
    assert result.iloc[[1,3]].isna().all()


def test_numeric_province_and_region_context():
    m = match({"city": ["Paternò", "Paternò", "Paterno"],
               "province": [87, 76, 76], "region": [19, 19, 17]},
              province=True, region=True)
    result = m.get_result()[cfg.TAG_CODICE_COMUNE]
    assert result.iloc[[0,2]].tolist() == [87033, 76100]
    assert pd.isna(result.iloc[1])


def test_fuzzy_and_manual_respect_context():
    m = match({"city": ["Praato", "Praato", "Milano"],
               "province": ["PO", "MI", "RM"]}, province=True)
    m.run_similarity_match(threshold=0.85)
    m.accept_similarity_result()
    result = m.get_result()[cfg.TAG_CODICE_COMUNE]
    assert result.iloc[0] == 100005
    assert result.iloc[1:].isna().all()
    m.use_manual_match({"Praato": "Prato", "Milano": "Milano"})
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].iloc[1:].isna().all()


def test_locality_with_context_and_repeatable_result(tmp_path):
    p = tmp_path / "locality.csv"
    pd.DataFrame({"name": ["Borgo Test", "Borgo Test"], "codice_comune": [87033, 76100]}).to_csv(p, index=False)
    m = match({"city": ["Borgo Test"] * 4, "province": ["CT", "PZ", "CT", "XX"],
               "region": ["Sicilia", "Basilicata", "Basilicata", "Sicilia"]},
              province=True, region=True)
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].isna().all()
    assert m.run_find_frazioni_local(p) == 2
    r = m.get_result()
    assert r[cfg.TAG_CODICE_COMUNE].iloc[:2].tolist() == [87033, 76100]
    assert r[cfg.TAG_CODICE_COMUNE].iloc[2:].isna().all()
    pd.testing.assert_frame_equal(r, m.get_result())


def test_single_helper_respects_both_contexts():
    assert get_geo_info_from_comune("Paternò", "CT", "Basilicata", False) is None
    r = get_geo_info_from_comune("Paternò", "CT", "Sicilia", False)
    assert r[cfg.TAG_CODICE_COMUNE] == 87033


def test_geo_data_quality_flags_conflict(monkeypatch, tmp_path):
    # No call to external services: no local hit and known incompatible context.
    monkeypatch.setenv("GEO_ITA_LOCALITIES_PATH", str(tmp_path / "missing.csv"))
    monkeypatch.delenv("GEO_ITA_BRAVE_API_KEY", raising=False)
    q = GeoDataQuality(pd.DataFrame({"city": ["Milano"], "province": ["RM"]}))
    q.set_comuni_tag("city")
    q.set_province_tag("province")
    q.start_check()
    r = q.get_results()
    assert len(r) == 1
    assert not r.solved.iloc[0]
    assert pd.isna(r[cfg.TAG_COMUNE + q.CORRECTION_SUFFIX].iloc[0])


def test_locality_cannot_override_ambiguous_official_name(tmp_path):
    p = tmp_path / "locality.csv"
    pd.DataFrame({"name": ["Paterno"], "codice_comune": [87033]}).to_csv(p, index=False)
    m = match({"city": ["Paterno"]})
    assert m.run_find_frazioni_local(p) == 0
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].isna().all()


def test_primary_province_abbreviations_and_region_codes():
    m = AddGeographicalInfo(pd.DataFrame({"province": ["PO", "MI", "MI"], "region": [9, 3, 9]}))
    m.set_province_tag("province")
    m.set_regioni_tag("region")
    m.run_simple_match()
    r = m.get_result()[cfg.TAG_CODICE_PROVINCIA]
    assert r.iloc[:2].tolist() == [100, 15]
    assert pd.isna(r.iloc[2])
