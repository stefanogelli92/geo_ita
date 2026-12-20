"""Build only from a trusted, locally verified ISTAT snapshot."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import pandas as pd
from geo_ita.src import config as cfg
from geo_ita.src._istat_update import LEVELS, MANIFEST, validate_snapshot
from geo_ita.src.definition import root_path

ROOT = Path(__file__).resolve().parents[1]


def export_snapshot(base, bundle):
    report = validate_snapshot(base)
    print(json.dumps(report, indent=2), flush=True)
    metadata = json.loads((base / MANIFEST).read_text(encoding="utf-8")) if (base / MANIFEST).exists() else {}
    metadata.update(year=report["year"], national_total=report["population"])
    bundle.mkdir()
    (bundle / "istat_snapshot.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for name, config in (("registry", cfg.registry_comuni), ("population", cfg.popolazione_comuni),
                         ("changes", cfg.variazioni_amministrative)):
        frame = pd.read_pickle(base / config["path"])
        frame.to_json(bundle / (name + ".json"), orient="split", index=False, force_ascii=False)
    archive = (base / cfg.registry_comuni["path"]).with_name("ANPR_archivio_comuni.csv")
    pd.read_csv(archive, dtype=str, keep_default_na=False, usecols=[
        "CODISTAT", "CODCATASTALE", "DATAISTITUZIONE", "DATACESSAZIONE", "DENOMINAZIONE_IT"
    ]).to_csv(bundle / "anpr.csv", index=False)
    for name, _, shape, _, _ in LEVELS:
        layer = next((base / shape["path"]).glob("*.shp"))
        target = bundle / name
        target.mkdir()
        for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
            src = layer.with_suffix(suffix)
            if suffix != ".cpg" or src.exists():
                shutil.copyfile(src, target / src.name)
    shutil.copyfile(ROOT / "docs/DATA_SOURCES.txt", bundle / "DATA_SOURCES.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        project = Path(temp)
        for f in ("setup.py", "pyproject.toml", "MANIFEST.in", "requirements.txt", "README.md", "LICENSE"):
            shutil.copyfile(ROOT / f, project / f)
        (project / "docs").mkdir()
        shutil.copyfile(ROOT / "docs/DATA_SOURCES.txt", project / "docs/DATA_SOURCES.txt")
        package = project / "geo_ita"
        (package / "_postal_data").mkdir(parents=True)
        shutil.copyfile(ROOT / "geo_ita/_postal_data/garda.zip", package / "_postal_data/garda.zip")
        for folder in ("geo_ita", "geo_ita/src"):
            (project / folder).mkdir(exist_ok=True)
            for src in (ROOT / folder).glob("*.py"):
                shutil.copyfile(src, project / folder / src.name)
        export_snapshot(root_path, package / "_snapshot")
        subprocess.run([sys.executable, "-m", "build"], cwd=project, check=True)
        artifacts = list((project / "dist").iterdir())
        wheel, = [f for f in artifacts if f.suffix == ".whl"]
        with ZipFile(wheel) as z:
            if z.testzip() or "geo_ita/_snapshot/istat_snapshot.json" not in z.namelist():
                raise ValueError("Missing or corrupt bundled data")
            if not any(n.endswith(".dist-info/licenses/LICENSE") for n in z.namelist()):
                raise ValueError("Missing software license")
            if any(f.endswith((".pkl", ".pbf", ".env")) or "/data_sources/" in f for f in z.namelist()):
                raise ValueError("Unexpected local file in wheel")
        subprocess.run([sys.executable, "-m", "twine", "check", "--strict", *map(str, artifacts)], check=True)
        args.out.mkdir(exist_ok=True, parents=True)
        for f in artifacts:
            print(f.name, f.stat().st_size)
            shutil.copyfile(f, args.out / f.name)


if __name__ == "__main__":
    main()
