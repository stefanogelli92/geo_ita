"""Regression tests for offline defaults, row lineage and optional diagnostics."""
import pandas as pd
import pytest
from geo_ita.data_enrichment import AddGeographicalInfo, GeoDataQuality, get_geo_info_from_comune
from geo_ita.src import _data_enrichment as enrichment


def block_network(*args, **kwargs):
    pytest.fail("Unexpected external service")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("GEO_ITA_LOCALITIES_PATH", str(tmp_path / "absent.csv"))
    monkeypatch.setenv("GEO_ITA_BRAVE_API_KEY", "dummy")
    monkeypatch.setattr(enrichment, "Nominatim", block_network)
    monkeypatch.setattr(enrichment, "search_urls", block_network)
    monkeypatch.setattr(enrichment.requests.sessions.Session, "request", block_network)


def quality(df):
    q = GeoDataQuality(df)
    q.set_comuni_tag("city")
    q.set_province_tag("province")
    return q


@pytest.mark.parametrize("with_key", [False, True])
def test_row_lineage_and_summary(with_key):
    df = pd.DataFrame({"id": [45, 99, 50, 42, 33], "city": ["Prato", "Milano", "Prato", "Milano", "Milano"],
                       "province": ["PO", "RM", "PO", "RM", "MI"]}, index=[6, 9, 6, 9, 8])
    q = quality(df)
    if with_key:
        q.set_unique_key_column("id")
    q.start_check()
    result = q.get_results()
    assert result.index.tolist() == [9, 9]
    if with_key:
        assert result.id.tolist() == [99, 42]
    assert q.get_results(distinct=True).affected_rows.tolist() == [2]
    summary = q.get_summary()
    assert summary["rows"]["total"] == 5 and summary["rows"]["issue_rate"] == .4
    assert summary["distinct"]["total"] == 3 and summary["distinct"]["issues"] == 1
    assert len(q.original_df) == 3


def test_nulls_and_rerun():
    q = quality(pd.DataFrame({"city": [None, None, "Prato"], "province": ["PO", "PO", "PO"]}))
    for _ in range(2):
        q.start_check()
        assert len(q.get_results()) == 2
        assert q.get_summary()["distinct"]["total"] == 2


def test_empty_and_unconfigured():
    q = quality(pd.DataFrame({"city": [], "province": []}))
    with pytest.raises(ValueError):
        q.get_results()
    q.start_check()
    assert q.get_summary()["rows"]["total"] == 0
    assert q.get_results().empty


def test_unknown_name_offline():
    name = "Zzz Test Xyz"
    q = quality(pd.DataFrame({"city": [name], "province": ["PO"]}))
    q.start_check()
    assert q.get_summary()["rows"]["unresolved"] == 1
    assert get_geo_info_from_comune(name, "PO") is None


def test_optional_diagnostics_and_conflicts():
    df = pd.DataFrame({"city": ["Prato", "PRATO", "Calliano", "Milano", "Paterno", None, "Prato"],
                       "province": ["PO", "PO", "AT", "RM", None, "TO", "PO"]}, index=[4,4,0,1,7,9,10])
    m = AddGeographicalInfo(df)
    m.set_comuni_tag("city")
    m.set_province_tag("province")
    m.run_simple_match()
    plain = m.get_result()
    assert "match_method" not in plain
    result = m.get_result(include_diagnostics=True)
    pd.testing.assert_frame_equal(plain, result[plain.columns])
    assert result.match_method.iloc[:3].tolist() == ["exact", "normalized", "historical_name"]
    assert result.match_status.iloc[3:6].tolist() == ["unresolved", "ambiguous", "missing"]
    assert result.match_reason.iloc[3] == "context_conflict"
    assert result.match_score.isna().all()
    assert m.get_result(suffix="_new", include_diagnostics=True).match_method_new.iloc[-1] == "exact"


def test_code_diagnostics_and_name_collision():
    m = AddGeographicalInfo(pd.DataFrame({"code": ["092009", "087033"], "match_reason": ["x","y"]}))
    m.set_comuni_tag("code")
    m.run_simple_match()
    with pytest.raises(ValueError):
        m.get_result(include_diagnostics=True)
    result = m.get_result(include_diagnostics=True, suffix="_out")
    assert result.match_method_out.tolist() == ["historical_code", "code"]
    assert result.match_reason.tolist() == ["x","y"]


def test_local_manual_and_similarity(tmp_path):
    m = AddGeographicalInfo(pd.DataFrame({"city": ["Borgo Test", "Praato", "My Test"], "province": ["PO"]*3}))
    m.set_comuni_tag("city")
    m.set_province_tag("province")
    m.run_simple_match()
    path = tmp_path / "places.csv"
    path.write_text("name,codice_comune\nBorgo Test,100005\n", encoding="utf-8")
    m.run_find_frazioni_local(path)
    m.run_similarity_match(threshold=.85)
    assert m.get_result(include_diagnostics=True).match_score.isna().all()
    m.accept_similarity_result()
    m.use_manual_match({"My Test": "Prato"})
    r = m.get_result(include_diagnostics=True)
    assert r.match_method.tolist() == ["locality", "fuzzy", "manual"]
    assert .85 <= r.match_score.iloc[1] < 1 and r.match_score.count() == 1


def test_offline_report(tmp_path):
    q = quality(pd.DataFrame({"id": [1,2], "city": ["Milano"]*2, "province": ["RM"]*2}))
    q.set_unique_key_column("id")
    q.start_check()
    for distinct in (False, True):
        path = tmp_path / f"report-{distinct}.html"
        q.plot_result(distinct=distinct, save_in_path=str(path))
        assert path.stat().st_size > 10000
        assert len(q.plot_data) == (1 if distinct else 2)


def test_map_and_coordinates_offline(tmp_path):
    from geo_ita.plot import plot_point_map_interactive
    from bokeh.models import TileRenderer
    df = pd.DataFrame({"city": ["Milano", "Milano"], "province": ["MI", "MI"],
                       "lat": [43.88, 43.88], "lon": [11.1, 11.1]})
    before = df.copy()
    q = quality(df)
    q.set_latitude_longitude_tag(longitude_column="lon", latitude_column="lat")
    q.start_check()
    assert q.get_summary()["rows"]["issues"] == 2
    assert q.get_summary()["distinct"]["total"] == 1
    pd.testing.assert_frame_equal(df, before)
    q.plot_result(save_in_path=str(tmp_path / "quality.html"))
    assert not list(q._create_map_plot().select({"type": TileRenderer}))
    plot = plot_point_map_interactive(df, latitude_column="lat", longitude_column="lon",
                                      show_plot=False, table=False)
    assert not list(plot.select({"type": TileRenderer}))
    assert plot.x_range.start < plot.renderers[-1].data_source.data["x"][0] < plot.x_range.end


def test_explicit_external_opt_in(monkeypatch):
    calls = []
    class FakeGeocoder:
        def __init__(self, **kwargs):
            calls.append("init")

        def geocode(self, *args, **kwargs):
            calls.append("query")
            return None

    monkeypatch.setattr(enrichment, "Nominatim", FakeGeocoder)
    m = AddGeographicalInfo(pd.DataFrame({"city": ["Zzz Test Xyz"]}))
    m.set_comuni_tag("city")
    m.run_simple_match()
    m.run_find_frazioni()
    assert not calls
    m.run_find_frazioni(allow_external_services=True)
    assert "query" in calls


def test_many_repeated_rows():
    df = pd.DataFrame({"city": ["Prato"]*10000 + ["Milano"]*80000 + ["Firenze"]*10000,
                       "province": ["PO"]*10000 + ["MI"]*80000 + ["RM"]*10000})
    df["id"] = range(len(df))
    q = quality(df)
    q.set_unique_key_column("id")
    q.start_check()
    assert q.get_summary()["rows"]["issue_rate"] == .1
    assert q.get_summary()["distinct"]["total"] == 3
    assert q.get_results().id.tolist() == list(range(90000, 100000))
    assert q.get_results(distinct=True).affected_rows.tolist() == [10000]
