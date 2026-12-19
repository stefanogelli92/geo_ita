"""Offline regression tests for single-year refresh and recovery."""
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
from shapely.geometry import box
from geo_ita.src import _istat_update as u


@pytest.fixture
def staged(tmp_path, monkeypatch):
    first = Path("data_sources/first")
    second = Path("data_sources/second")
    monkeypatch.setattr(u, "MANAGED", [first, second])
    def build(base, year):
        (base / first).parent.mkdir()
        (base / first).write_text(str(year))
        (base / second).mkdir()
        (base / second / "shape").write_text(str(year))
    monkeypatch.setattr(u, "_build", build)
    monkeypatch.setattr(u, "validate_snapshot", lambda base, **kw: {
        "year": int((base / first).read_text()), "warnings": []})
    return tmp_path, first, second, build


def test_install_backup_and_preview(staged):
    root, first, second, build = staged
    assert u.refresh(root, 2024)["backup"] is None
    local = root / "data_sources/localities.csv"
    local.write_text("unchanged")
    assert not u.refresh(root, 2025, dry_run=True)["published"]
    assert (root / first).read_text() == "2024"
    report = u.refresh(root, 2025)
    assert (Path(report["backup"]) / second / "shape").read_text() == "2024"
    assert (root / first).read_text() == "2025"
    assert local.read_text() == "unchanged"


def test_reject_partial_publication(staged, monkeypatch):
    root, first, second, build = staged
    build(root, 2024)
    replace = u.os.replace
    def fail(src, dest):
        if dest == root / second and "backup-" not in str(src):
            raise PermissionError("locked layer")
        replace(src, dest)
    monkeypatch.setattr(u.os, "replace", fail)
    with pytest.raises(PermissionError):
        u.refresh(root, 2025)
    assert (root / first).read_text() == (root / second / "shape").read_text() == "2024"


def test_validation_error_no_publish(staged, monkeypatch):
    root, first, second, build = staged
    build(root, 2024)
    def reject(*args, **kwargs):
        raise ValueError("coverage")
    monkeypatch.setattr(u, "validate_snapshot", reject)
    with pytest.raises(ValueError, match="coverage"):
        u.refresh(root)
    assert (root / first).read_text() == "2024"


def test_whole_year_fallback_only_for_automatic(staged, monkeypatch):
    root, first, second, build = staged
    current = u.date.today().year
    def unavailable(base, year):
        build(base, year)
        if year == current:
            raise u.Unavailable("missing layer")
    monkeypatch.setattr(u, "_build", unavailable)
    with pytest.raises(u.Unavailable):
        u.refresh(root, current)
    assert not (root / first).exists()
    assert u.refresh(root)["year"] == current - 1
    assert (root / first).read_text() == (root / second / "shape").read_text() == str(current - 1)


def test_same_total_wrong_units():
    df = pd.DataFrame(dict(code=[1, 2], popolazione=[3, 5], superficie_km2=[1., 1.],
                           geometry=[box(0,0,1,1), box(1,1,2,2)]))
    with pytest.raises(ValueError, match="Population"):
        u._check_level(df, "code", pd.Series({1:5, 2:3}))
    df.loc[0,"geometry"] = None
    with pytest.raises(ValueError, match="geometry"):
        u._check_level(df, "code", pd.Series({1:3, 2:5}))


def test_sdmx_multiple_years_and_crosswalk(monkeypatch, tmp_path):
    registry = pd.DataFrame({u.data._REGISTRY_CODE:[118005], u.data._POPULATION_CODE_ALIAS:["111007"]})
    for source in [u.cfg.registry_comuni, u.cfg.popolazione_comuni]:
        (tmp_path / source["path"]).parent.mkdir(parents=True)
    registry.to_pickle(tmp_path / u.cfg.registry_comuni["path"])
    table = pd.DataFrame(dict(TIME_PERIOD=["2025","2025","2026","2026"], REF_AREA=["IT","111007"]*2,
                              value=[10,10,20,20], FREQ="A", AGE="TOTAL", SEX="9", MARITAL_STATUS="99",
                              DATA_TYPE="JAN"))
    monkeypatch.setattr(u.data, "_download_file", lambda *args: None)
    monkeypatch.setattr(u.sdmx, "read_sdmx", lambda p: SimpleNamespace(data=[SimpleNamespace(obs=[1])]))
    monkeypatch.setattr(u.sdmx, "to_pandas", lambda _: table)
    assert u._population(tmp_path, 2026)[1] == 20
    assert pd.read_pickle(tmp_path / u.cfg.popolazione_comuni["path"])["Codice Comune"].tolist() == ["118005"]
    table.loc[2, "value"] = 21
    with pytest.raises(ValueError, match="national total"):
        u._population(tmp_path, 2026)
