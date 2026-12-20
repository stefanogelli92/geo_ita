import pandas as pd
import pytest
from geo_ita.batch import check_quality
from geo_ita.data_enrichment import GeoDataQuality


@pytest.mark.parametrize("polars", [False, True])
def test_postal_is_optional_but_binding(polars, monkeypatch, tmp_path):
    from geo_ita.src import _postal_update
    monkeypatch.setattr(_postal_update, "LOCAL", tmp_path / "none.zip")
    raw = {"city": ["Prato", "Milano", "Prato", "Pratoo", "Prato", "Roma"],
           "code": ["100005", "015146", "015146", "100005", "100005", "058091"],
           "zip": ["20121", "59100", "20121", "20121", None, "00184"]}
    data = pytest.importorskip("polars").DataFrame(raw) if polars else pd.DataFrame(raw)
    plain = check_quality(data, comune="city", codice_comune="code")
    out = check_quality(data, comune="city", codice_comune="code", cap="zip")
    assert not plain["check"][0] and "cap_status" not in plain.columns
    assert list(out["cap_check"]) == [True, True, False, True, True, False]
    assert list(out["quality_status"]) == ["proposed", "review", "review", "proposed", "proposed", "valid"]
    assert out["cap_correction"][0] == out["cap_correction"][4] == "59100"
    assert pd.isna(out["cap_correction"][1])
    assert pd.isna(out["municipality_candidate"][2])
    assert out["municipality_status"][2] == "conflict"
    assert out["municipality_candidate"][1] == 15146
    assert out["zip"][0] == "20121"


def test_invalid_coordinates_and_partial_results():
    data = pd.DataFrame({"city": ["Prato", "Pratoo", "Prato"], "x": [None, None, 11.097],
                         "y": [None, 43.88, 43.881], "zip": ["59100"] * 3})
    out = check_quality(data, comune="city", longitude="x", latitude="y", cap="zip")
    assert out.quality_status.tolist() == ["review", "partial", "valid"]
    assert out.coordinates_check.tolist() == [True, True, False]
    assert out.municipality_candidate.tolist() == [100005]*3


def test_independent_identifier_columns():
    data = pd.DataFrame({"city": ["Prato", "Prato"], "code": ["100005", "100005"],
                         "prov": ["Prato"]*2, "p": ["100", "100"],
                         "r": ["09", "09"], "abbr": ["PO", "FI"]})
    out = check_quality(data, comune="city", provincia="prov", codice_comune="code",
                        codice_provincia="p", codice_regione="r", sigla="abbr")
    assert out.check.tolist() == [False, True]
    assert out.province_abbr_correction.iloc[1] == "PO"
    assert out.solved.tolist() == [False, True]


def test_region_alias_and_sigla():
    data = pd.DataFrame({"city": ["Bolzano", "Prato"], "region": ["PROV. AUTON. BOLZANO", "Toscana"],
                         "prov": ["BZ", None]})
    out = check_quality(data, comune="city", regione="region", provincia="prov")
    assert out.municipality_candidate.tolist() == [21008, 100005]
    assert out.denominazione_provincia_correction.iloc[1] == "PO"


def test_cap_issue_survives_another_proposal():
    data = pd.DataFrame({"city": ["Milanoo"], "code": ["015146"], "zip": ["59100"]})
    q = GeoDataQuality(data)
    q.set_comuni_tag("city")
    q.set_istat_tags(comune="code")
    q.set_cap_tag("zip")
    q.start_check()
    row = q.get_results().iloc[0]
    assert row.denominazione_comune_correction == "milano"
    assert row.quality_status == "partial" and not row.solved


def test_partial_postal_coverage_and_proposals():
    ref = pd.DataFrame({"cap": ["20121", "20121", "20122"], "codice_comune": [15146, 1, 15146]})
    data = pd.DataFrame({"city": ["Milano", "Prato", "Pratoo", "Milanoo"],
                         "zip": ["20121", "20122", "99999", "20122"]})
    out = check_quality(data, comune="city", cap="zip", reference=ref)
    assert out.cap_status.tolist() == ["compatible_shared", "uncovered_code", "unknown_cap", "compatible"]
    assert not out.cap_check.any() and not out.cap_veto.any()
    assert out.quality_status.tolist() == ["valid", "valid", "proposed", "proposed"]


def test_conflicting_point_does_not_invalidate_compatible_cap():
    data = pd.DataFrame({"city": ["Torino"], "code": ["001272"], "zip": ["10123"],
                         "x": [7.60284957264712], "y": [45.003342205568]})
    out = check_quality(data, comune="city", codice_comune="code", cap="zip",
                        longitude="x", latitude="y")
    assert out.cap_status.iloc[0] == "compatible"
    assert out.cap_point_status.iloc[0] == "conflict"
    assert out.check.iloc[0] and not out.cap_check.iloc[0] and not out.solved.iloc[0]
