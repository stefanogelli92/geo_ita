from zipfile import ZipFile
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box, Point
from geo_ita.data_enrichment import GeoDataQuality
from geo_ita.postal import PostalIndex, _zones


def test_reference(tmp_path):
    text = "cap;codice_istat\n00100;000001\n00100;000002\n00101;000001\n00101;000001\n"
    path = tmp_path / "ref.csv"
    path.write_text(text)
    with ZipFile(path.with_suffix(".zip"), "w") as z:
        z.writestr("csv/gi_cap.csv", text)
    for source in (path, path.with_suffix(".zip")):
        ref = PostalIndex(source)
        assert ref.status("00100", 2) == "compatible_shared"
        assert ref.status("00101", 1) == "compatible"
        assert ref.status("00101", 2) == "conflict"
        assert ref.status("00100", 3) == "uncovered_code"
        assert ref.status("00100") == "no_match"
        assert ref.status("99999", 1) == "unknown_cap"
        assert ref.status(100, 1) == "malformed"
        assert ref.status(pd.NA, 1) == "missing"
    with pytest.raises(ValueError):
        PostalIndex(pd.DataFrame({"cap": ["123"], "codice_comune": [1]}))


def test_format():
    rows = pd.DataFrame({"zip": ["123", "00101", None, "123", 59100.0]}, index=[1]*5)
    q = GeoDataQuality(rows)
    q.set_cap_tag("zip", reference=False)
    q.start_check()
    assert q.get_results(all_rows=True).cap_status.tolist() == [
        "malformed", "format_only", "missing", "malformed", "format_only"]
    assert q.get_summary()["rows"]["issues"] == 3
    assert q.get_results(distinct=True).affected_rows.tolist() == [2, 1]
    q._prepare_plot_data()
    assert "cap_status" in q.plot_data
    assert q._prepare_perc_and_legend_data()[1][0, 3] == "cap_check"


def test_polygon_coverage():
    zones = gpd.GeoDataFrame({"cap": ["00001", "00002"]},
                             geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs=4326)
    points = pd.Series([Point(x, .5) for x in [.5, 1, 1.5, 3, 0]])
    caps = pd.Series(["00001"]*5)
    assert _zones(zones, points, caps).tolist() == [
        "compatible", "ambiguous", "conflict", "outside_coverage", "ambiguous"]
    with pytest.raises(ValueError):
        _zones(zones.set_crs(None, allow_override=True), points, caps)


def test_empty_and_unknown_reference():
    for values in ([], ["99999"]):
        q = GeoDataQuality(pd.DataFrame({"zip": values}))
        q.set_cap_tag("zip", pd.DataFrame({"cap": ["00101"], "codice_comune": [1]}))
        q.start_check()
        assert q.get_results(all_rows=True).cap_status.tolist() == ["unknown_cap"] * len(values)
        assert q.get_results().empty


def test_packaged_reference(monkeypatch, tmp_path):
    from geo_ita.src import _postal_update as u
    monkeypatch.setattr(u, "LOCAL", tmp_path / "postal.zip")
    ref = PostalIndex()
    assert len(ref.by_cap) == 4671 and sum(map(len, ref.by_cap.values())) == 8458
    assert ref.status("59100", 100005) == "compatible"
    assert ref.status("00184", "058091") == "compatible"
    assert ref.status("20121", 100005) == "conflict"


def test_update_atomic(monkeypatch, tmp_path):
    import geo_ita.data
    from geo_ita.src import _postal_update as u
    monkeypatch.setattr(u, "LOCAL", tmp_path / "active.zip")
    codes = PostalIndex(u.BUNDLED).codes
    monkeypatch.setattr(geo_ita.data, "get_df_comuni", lambda: pd.DataFrame({"codice_comune": list(codes)}))
    assert not u.update_cap(archive=u.BUNDLED, dry_run=True)["installed"]
    assert not u.LOCAL.exists()
    assert u.update_cap(archive=u.BUNDLED)["installed"]
    assert u.active_path() == u.LOCAL
    old = u.LOCAL.read_bytes()
    broken = tmp_path / "short.zip"
    with ZipFile(broken, "w") as archive:
        archive.writestr("csv/gi_cap.csv", "cap;codice_istat\n59100;100005\n")
    with pytest.raises(ValueError, match="coverage"):
        u.update_cap(archive=broken)
    assert u.LOCAL.read_bytes() == old
    assert u.update_cap(check=True)["postal_codes"] == 4671


def test_download_selection(monkeypatch):
    from geo_ita.src import _postal_update as u
    monkeypatch.setattr(u, "_fetch", lambda *args: b"/gi_db_comuni/gi_db_comuni-2026-12-18-49b5e.zip")
    assert u._latest().endswith("2026-12-18-49b5e.zip")
    monkeypatch.setattr(u, "_fetch", lambda *args: b"<html>not available</html>")
    with pytest.raises(ValueError):
        u._latest()


def test_polars_without_istat(tmp_path, monkeypatch):
    from geo_ita.src import _postal_update as u
    from geo_ita.batch import check_quality
    monkeypatch.setattr(u, "LOCAL", tmp_path / "not-installed.zip")
    pl = pytest.importorskip("polars")
    result = check_quality(pl.DataFrame({"zip": ["59100", "123"]}), cap="zip")
    assert result["cap_status"].to_list() == ["no_match", "malformed"]
