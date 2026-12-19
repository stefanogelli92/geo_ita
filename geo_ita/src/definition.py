"""Location of editable data and writable installed snapshot data."""
import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
BUNDLE = PACKAGE / "_snapshot"


def data_home(package=PACKAGE):
    if os.environ.get("GEO_ITA_HOME"):
        return Path(os.environ["GEO_ITA_HOME"]).expanduser().resolve()
    if (package.parent / "pyproject.toml").is_file() and (package.parent / "tools/update_istat.py").exists():
        return package
    if sys.platform == "win32":
        home = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        home = Path.home() / "Library/Application Support"
    else:
        home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return home / "geo_ita"


root_path = data_home()
