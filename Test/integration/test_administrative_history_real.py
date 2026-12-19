"""Regression tests against the reference data installed with geo_ita."""
import pandas as pd
import pytest
from geo_ita.data import get_df_comuni
from geo_ita.data_enrichment import AddGeographicalInfo, GeoDataQuality
from geo_ita.src import config as cfg
from geo_ita.src.definition import root_path
from geo_ita.src._administrative_history import OLD_CODE, CURRENT_CODE, normalize_code


def test_istat_2026_crosswalk_all_changed_codes():
    raw = pd.read_pickle(root_path / cfg.registry_comuni["path"])
    current = get_df_comuni()
    dated = list((root_path / cfg.shape_comuni["path"]).glob("*01012026*.shp"))
    if not dated or OLD_CODE not in raw:
        pytest.skip("Requires the updated ISTAT 2026 snapshot with the official crosswalk")
    old = raw[OLD_CODE].map(normalize_code)
    new = raw[CURRENT_CODE].map(normalize_code)
    changed = old.notna() & old.ne(new)
    assert changed.sum() == 377
    df = pd.DataFrame({"source_code": old[changed].astype(int).astype(str).str.zfill(6).tolist()})
    matcher = AddGeographicalInfo(df)
    matcher.set_comuni_tag("source_code")
    matcher.run_simple_match()
    result = matcher.get_result()
    assert len(result) == len(df)
    assert result.source_code.tolist() == df.source_code.tolist()
    assert result[cfg.TAG_CODICE_COMUNE].tolist() == new[changed].tolist()
    assert matcher.get_n_not_matched() == 0


def test_real_fusion_by_code_and_name():
    for source in [["048016", "048023"], ["Figline Valdarno", "Incisa in Val d'Arno"]]:
        m = AddGeographicalInfo(pd.DataFrame({"source": source}))
        m.set_comuni_tag("source")
        m.run_simple_match()
        assert m.get_result()[cfg.TAG_CODICE_COMUNE].tolist() == [48052, 48052]


def test_quality_numeric_historical_and_invalid():
    df = pd.DataFrame({"source": ["048016", "048023", "048052", "999999", "048052.5", " 048052 "]},
                      index=[101, 102, 103, 104, 105, 106])
    q = GeoDataQuality(df)
    q.set_comuni_tag("source")
    q.start_check()
    result = q.get_results()
    assert result.index.tolist() == [101, 102, 104, 105]
    assert result.loc[[101, 102], cfg.TAG_COMUNE + q.CORRECTION_SUFFIX].tolist() == [48052, 48052]
    assert result.loc[[101, 102], "solved"].all()
    assert not result.loc[[104, 105], "solved"].any()
    assert result.loc[[104, 105], cfg.TAG_COMUNE + q.CORRECTION_SUFFIX].isna().all()


def test_current_codes_unchanged():
    registry = get_df_comuni()
    df = pd.DataFrame({"source": registry[cfg.TAG_CODICE_COMUNE].tolist()})
    m = AddGeographicalInfo(df)
    m.set_comuni_tag("source")
    m.run_simple_match()
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].tolist() == df.source.tolist()


def test_single_municipality_helper_accepts_historical_code():
    from geo_ita.data_enrichment import get_geo_info_from_comune
    result = get_geo_info_from_comune("048016")
    assert result[cfg.TAG_CODICE_COMUNE] == 48052
