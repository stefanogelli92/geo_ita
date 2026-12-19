"""Small deterministic tests: no downloads or prepared geographic datasets."""
import pandas as pd
import pytest
from geo_ita.src import config as cfg
from geo_ita.src._administrative_history import (
    AdministrativeHistory, CURRENT_CODE, OLD_CODE, TARGET_CODE, EVENT, OLD_NAME, normalize_code,
)


def registry():
    return pd.DataFrame({
        cfg.TAG_CODICE_COMUNE: [118006, 48052, 112001, 113017],
        cfg.TAG_CODICE_PROVINCIA: [118, 48, 112, 113],
        cfg.TAG_COMUNE: ["Cagliari", "Figline e Incisa Valdarno", "Alghero", "Olbia"],
    })


def events(*rows):
    return pd.DataFrame(rows, columns=[EVENT, CURRENT_CODE, TARGET_CODE, OLD_NAME])


def test_chain_fusion_current_and_unknown():
    h = AdministrativeHistory(registry(), events(
        ("AP", 100001, 100002, "Old A"), ("ES", 100002, 48052, "Old B"),
        ("ES", 100003, 48052, "Old C"), ("CE", 100004, 118006, "Other"),
    ))
    assert h.resolve_code("100001") == h.resolve_code("100003") == 48052
    assert h.resolve_code("048052") == 48052
    assert h.resolve_code(100004) is None  # partial boundary change
    assert h.resolve_code(999999) is None


def test_split_cycle_and_missing_destination_block():
    h = AdministrativeHistory(registry(), events(
        ("ES", 100001, 48052, "Split"), ("ES", 100001, 118006, "Split"),
        ("AP", 100002, 100003, "Cycle"), ("AP", 100003, 100002, "Cycle"),
        ("ES", 100004, 48052, "Incomplete"), ("ES", 100004, None, "Incomplete"),
    ))
    for c in [100001, 100002, 100003, 100004]:
        assert h.resolve_code(c) is None


def test_alias_and_anpr_code_changes():
    crosswalk = pd.DataFrame({OLD_CODE: ["092009"], CURRENT_CODE: [118006]})
    anpr = pd.DataFrame([
        ("090001", "A100", "1900-01-01", "2005-12-31", "Old A"),
        ("107001", "A100", "2006-01-01", "2016-12-31", "Old A"),
        ("112001", "A100", "2017-01-01", "9999-12-31", "Alghero"),
        ("090002", "A101", "1900-01-01", "2025-12-31", "Old B"),
        ("113017", "A101", "2026-01-01", "9999-12-31", "Olbia"),
    ], columns=["CODISTAT", "CODCATASTALE", "DATAISTITUZIONE", "DATACESSAZIONE", "DENOMINAZIONE_IT"])
    h = AdministrativeHistory(registry(), anpr=anpr, registry=crosswalk)
    assert h.resolve_code("092009") == 118006
    assert h.resolve_code("090001") == 112001
    assert h.resolve_code("107001") == 112001
    assert h.resolve_province(90) is None  # split between provinces 112 and 113
    assert h.resolve_province(107) == 112


def test_reused_identifier_is_not_guessed():
    anpr = pd.DataFrame([
        ("090001", "A100", "1900-01-01", "2005-12-31", "Old A"),
        ("112001", "A100", "2006-01-01", "9999-12-31", "Alghero"),
        ("090001", "A101", "2006-01-01", "2025-12-31", "Old B"),
        ("113017", "A101", "2026-01-01", "9999-12-31", "Olbia"),
    ], columns=["CODISTAT", "CODCATASTALE", "DATAISTITUZIONE", "DATACESSAZIONE", "DENOMINAZIONE_IT"])
    h = AdministrativeHistory(registry(), anpr=anpr)
    assert h.resolve_code("090001") is None


@pytest.mark.parametrize("value,expected", [
    (" 092009 ", 92009), ("092009.0", 92009), (92009.0, 92009),
    (92009.5, None), ("bad", None), (None, None), (True, None), ("1234567", None),
])
def test_normalization(value, expected):
    assert normalize_code(value) == expected


def test_name_ambiguity_can_only_be_resolved_by_context(monkeypatch):
    from geo_ita.src import _data_enrichment as enrichment
    from geo_ita.data_enrichment import AddGeographicalInfo
    r = registry()
    r[cfg.TAG_COMUNE + cfg.TAG_ITA_STRANIERA] = r[cfg.TAG_COMUNE]
    r[cfg.TAG_REGIONE] = ["Sardegna", "Toscana", "Sardegna", "Sardegna"]
    r[cfg.TAG_SIGLA] = ["CA", "FI", "SS", "SS"]
    r[cfg.TAG_PROVINCIA] = ["Cagliari", "Firenze", "Sassari", "Gallura"]
    h = AdministrativeHistory(r, events(
        ("ES", 100001, 48052, "Borgo Antico"),
        ("ES", 100002, 118006, "Borgo Antico"),
    ))
    monkeypatch.setattr(enrichment, "get_df", lambda level: r.copy())
    monkeypatch.setattr(enrichment, "load_history", lambda snapshot: h)
    m = AddGeographicalInfo(pd.DataFrame({"source": ["Borgo Antico"]}))
    m.set_comuni_tag("source")
    m.run_simple_match()
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].isna().all()
    m = AddGeographicalInfo(pd.DataFrame({"source": ["Borgo Antico"], "province": ["FI"]}))
    m.set_comuni_tag("source")
    m.set_province_tag("province")
    m.run_simple_match()
    assert m.get_result()[cfg.TAG_CODICE_COMUNE].tolist() == [48052]
