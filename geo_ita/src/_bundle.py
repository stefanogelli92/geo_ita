"""Create local working files from the packaged, non-pickle ISTAT sources."""
from pathlib import Path
import shutil
import tempfile
import json

import pandas as pd
from geo_ita.src import config as cfg
from geo_ita.src.definition import BUNDLE, root_path


def _restore(bundle, stage):
    from geo_ita.src import _data
    from geo_ita.src._istat_update import LEVELS, MANIFEST, validate_snapshot
    for name, _, shape, _, _ in LEVELS:
        folder = stage / shape["path"]
        folder.mkdir(parents=True)
        for part in (bundle / name).iterdir():
            shutil.copyfile(part, folder / part.name)
    for name, config in (("registry", cfg.registry_comuni), ("population", cfg.popolazione_comuni),
                         ("changes", cfg.variazioni_amministrative)):
        path = stage / config["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        table = json.loads((bundle / (name + ".json")).read_text(encoding="utf-8"))
        frame = pd.DataFrame(table["data"], columns=table["columns"])
        frame.to_pickle(path)
    shutil.copyfile(bundle / "anpr.csv", (stage / cfg.registry_comuni["path"]).with_name("ANPR_archivio_comuni.csv"))
    shutil.copyfile(bundle / "istat_snapshot.json", stage / MANIFEST)
    _data.create_df(base=stage)
    validate_snapshot(stage)


def ensure_snapshot(base=root_path, bundle=BUNDLE):
    if (base / cfg.df_comuni["path"]).is_file():
        return
    if not (bundle / "istat_snapshot.json").exists():
        raise FileNotFoundError("No ISTAT snapshot. Run python -m geo_ita.update_istat or install a data wheel.")
    from geo_ita.src._istat_update import MANAGED, _publish
    work = base / ".istat-update"
    work.mkdir(parents=True, exist_ok=True)
    # Build privately. Another process can finish first without exposing partial tables.
    with tempfile.TemporaryDirectory(dir=work) as folder:
        stage = Path(folder)
        _restore(bundle, stage)
        lock = work / "running"
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise RuntimeError("An ISTAT update is running. Retry after it completes.") from exc
        try:
            if (base / cfg.df_comuni["path"]).exists():
                return
            if any((base / p).exists() for p in MANAGED):
                raise RuntimeError(f"Incomplete local ISTAT data under {base}. Check files before updating.")
            _publish(base, stage)
        finally:
            lock.rmdir()
