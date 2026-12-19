import pytest
from geo_ita.src import _bundle, definition


def test_checkout_and_custom_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("GEO_ITA_HOME", raising=False)
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/update_istat.py").touch()
    package = tmp_path / "geo_ita"
    assert definition.data_home(package) == package
    monkeypatch.setenv("GEO_ITA_HOME", str(tmp_path / "custom"))
    assert definition.data_home(package) == tmp_path / "custom"


def test_installed_location_is_writable_user_space(tmp_path, monkeypatch):
    monkeypatch.delenv("GEO_ITA_HOME", raising=False)
    monkeypatch.setattr(definition.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert definition.data_home(tmp_path / "site-packages/geo_ita") == tmp_path / "local/geo_ita"


def test_missing_bundle_offline(tmp_path):
    with pytest.raises(FileNotFoundError, match="geo_ita.update_istat"):
        _bundle.ensure_snapshot(tmp_path, tmp_path / "missing")


def test_installed_reference_wins(tmp_path):
    active = tmp_path / "data_sources/df_comuni.pkl"
    active.parent.mkdir()
    active.write_bytes(b"selected reference")
    _bundle.ensure_snapshot(tmp_path, tmp_path / "missing")
    assert active.read_bytes() == b"selected reference"


def test_interrupted_first_use(tmp_path, monkeypatch):
    bundle = tmp_path / "packaged"
    bundle.mkdir()
    (bundle / "istat_snapshot.json").touch()
    def fail(source, stage):
        (stage / "data_sources").mkdir()
        raise ValueError("invalid input")
    monkeypatch.setattr(_bundle, "_restore", fail)
    with pytest.raises(ValueError, match="invalid input"):
        _bundle.ensure_snapshot(tmp_path, bundle)
    assert not (tmp_path / "data_sources").exists()
    assert not list((tmp_path / ".istat-update").iterdir())
