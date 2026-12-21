"""Release metadata and optional dependency checks, offline."""
from pathlib import Path
import pytest
from geo_ita.src import _plot

ROOT = Path(__file__).resolve().parents[2]


def test_attribution():
    attribution = (ROOT / "docs/DATA_SOURCES.txt").read_text(encoding="utf-8")
    assert "https://creativecommons.org/licenses/by/4.0/" in attribution
    assert "https://www.istat.it/note-legali/" in attribution
    assert "https://www.anagrafenazionale.interno.it/note-legali/" in attribution


@pytest.mark.parametrize("module,extra", [("contextily", "basemap"), ("contextily.tile", "basemap")])
def test_optional_plot_install_hint(monkeypatch, module, extra):
    def missing(name):
        raise ModuleNotFoundError(name=name.split(".")[0])
    monkeypatch.setattr(_plot, "import_module", missing)
    with pytest.raises(ImportError) as error:
        _plot._optional_plot_module(module, extra)
    assert f"geo-ita[{extra}]" in str(error.value)


def test_optional_import_does_not_hide_broken_dependencies(monkeypatch):
    def broken(name):
        raise ModuleNotFoundError(name="broken_dependency")
    monkeypatch.setattr(_plot, "import_module", broken)
    with pytest.raises(ModuleNotFoundError) as error:
        _plot._optional_plot_module("contextily", "basemap")
    assert error.value.name == "broken_dependency"
