"""Prepare and check a single ISTAT snapshot before replacing any installed file."""
from datetime import date
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from urllib.error import HTTPError
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import sdmx

from geo_ita.src import _data as data, config as cfg

log = logging.getLogger(__name__)
LEVELS = (
    ("comuni", cfg.df_comuni, cfg.shape_comuni, cfg.TAG_CODICE_COMUNE, "Com"),
    ("province", cfg.df_province, cfg.shape_province, cfg.TAG_CODICE_PROVINCIA, "Prov"),
    ("regioni", cfg.df_regioni, cfg.shape_regioni, cfg.TAG_CODICE_REGIONE, "Reg"),
)
MANIFEST = Path("data_sources/istat_snapshot.json")
MANAGED = [Path(c["path"]) for c in (
    cfg.registry_comuni, cfg.popolazione_comuni, cfg.variazioni_amministrative,
    cfg.shape_comuni, cfg.shape_province, cfg.shape_regioni, cfg.df_comuni,
    cfg.df_province, cfg.df_regioni, cfg.df_variazioni_mapping
)] + [Path(cfg.registry_comuni["path"]).with_name("ANPR_archivio_comuni.csv"), MANIFEST]


class Unavailable(ValueError):
    """A dated source is not published. Other failures must propagate."""


def _shapes(base, year):
    stem = f"Limiti0101{year}.zip"
    target = base / stem
    url = cfg.shape_comuni["link"]
    for link in (f"{url.rsplit('/',1)[0]}/{year}/{stem}", f"{url}0101{year}.zip"):
        try:
            data._download_file(link, target)
            break
        except HTTPError as exc:
            if exc.code != 404:
                raise
    else:
        raise Unavailable(f"No ISTAT boundaries for {year}")
    with ZipFile(target) as archive:
        for name, _, shape, _, prefix in LEVELS:
            folder = base / shape["path"]
            folder.mkdir()
            members = [p for p in archive.namelist()
                       if Path(p).name.startswith(prefix) and f"0101{year}" in Path(p).stem
                       and p.lower().endswith(".shp")]
            if len(members) != 1:
                raise ValueError(f"Expected one {name} layer for {year}, found {members}")
            for suffix in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
                member = members[0][:-4] + suffix
                if suffix == ".cpg" and member not in archive.namelist():
                    continue
                with archive.open(member) as src, (folder / Path(member).name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            if gpd.read_file(folder / Path(members[0]).name, rows=1).crs != cfg.SHAPE_CRS:
                raise ValueError(f"Unexpected CRS for {name}")
    return link


def _population(base, year):
    # Request a single dated series directly. Check dimension names and values
    # on the response so a change to the positional key cannot pass silently.
    url = ("https://esploradati.istat.it/SDMXWS/rest/data/22_289/"
           f"A..JAN.9.TOTAL.99?startPeriod={year}&endPeriod={year}")
    target = base / "population.xml"
    try:
        data._download_file(url, target)
    except HTTPError as exc:
        if exc.code == 404:
            raise Unavailable(f"No SDMX data for {year}") from exc
        raise
    message = sdmx.read_sdmx(target)
    if not message.data or not message.data[0].obs:
        raise Unavailable(f"No SDMX observations for {year}")
    frame = sdmx.to_pandas(message.data[0]).reset_index()
    frame = frame.loc[frame.TIME_PERIOD.astype(str).eq(str(year))]
    if frame.empty:
        raise Unavailable(f"No observations dated {year}")
    for col, value in dict(FREQ="A", AGE="TOTAL", SEX="9", MARITAL_STATUS="99",
                           DATA_TYPE="JAN").items():
        if not frame[col].astype(str).eq(value).all():
            raise ValueError(f"Unexpected SDMX dimension {col}")
    national = frame.loc[frame.REF_AREA == "IT", "value"]
    rows = frame.loc[frame.REF_AREA.astype(str).str.fullmatch(r"\d{6}"), ["REF_AREA", "value"]].copy()
    rows.columns = ["Codice Comune", "Popolazione"]
    registry = pd.read_pickle(base / cfg.registry_comuni["path"])
    aligned = data._align_population_to_registry(rows, registry)
    if len(national) != 1 or national.iloc[0] != aligned.Popolazione.sum():
        raise ValueError("Municipality sum differs from the SDMX national total")
    aligned.to_pickle(base / cfg.popolazione_comuni["path"])
    return url, int(national.iloc[0])


def _changes(base, year):
    path = base / "changes.zip"
    data._download_file(cfg.variazioni_amministrative["link"], path)
    with ZipFile(path) as archive:
        files = [f for f in archive.namelist() if f.lower().endswith(".csv")]
        if len(files) != 1:
            raise ValueError("Expected one administrative changes CSV")
        with archive.open(files[0]) as src:
            df = pd.read_csv(src, encoding="latin-1", sep=";")
    dates = pd.to_datetime(df["Data decorrenza validità amministrativa"], format="%d/%m/%Y")
    keep = (dates <= pd.Timestamp(year, 1, 1)) | (dates.isna() & (df["Anno"] < year))
    df.loc[keep].to_pickle(base / cfg.variazioni_amministrative["path"])


def _build(base, year):
    for path in MANAGED:
        (base / path).parent.mkdir(parents=True, exist_ok=True)
    shape_url = _shapes(base, year)
    data._fetch_registry_for_year(year, base=base)
    pop_url, total = _population(base, year)
    _changes(base, year)
    data.create_df(base=base)
    meta = dict(year=year, national_total=total, shape_url=shape_url, population_url=pop_url,
                registry_url=cfg.registry_comuni["link"], changes_url=cfg.variazioni_amministrative["link"])
    (base / MANIFEST).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _check_level(frame, code, expected):
    if frame.empty or frame[code].isna().any() or not frame[code].is_unique:
        raise ValueError(f"Missing or duplicate identifiers in {code}")
    actual = frame.set_index(code)[cfg.TAG_POPOLAZIONE]
    if set(expected.index) != set(actual.index) or actual.isna().any() or not (
            actual.reindex(expected.index) == expected).all():
        raise ValueError(f"Population or coverage mismatch for {code}")
    geometry = gpd.GeoSeries(frame.geometry)
    if geometry.isna().any() or geometry.is_empty.any() or not geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]).all():
        raise ValueError(f"Missing or unexpected geometry for {code}")
    area = frame[cfg.TAG_SUPERFICIE]
    if not np.isfinite(area).all() or (area <= 0).any():
        raise ValueError(f"Invalid surface for {code}")
    return frame.loc[~geometry.is_valid, code].astype(int).tolist()


def validate_snapshot(base, *, locality_base=None):
    """Check trusted local sources, joins, totals by unit and shape dates offline."""
    manifest = base / MANIFEST
    meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    registry = data._get_registry_df(base=base)
    if registry[[cfg.TAG_CODICE_COMUNE, cfg.TAG_CODICE_PROVINCIA, cfg.TAG_CODICE_REGIONE]].isna().any().any():
        raise ValueError("Missing administrative codes")
    population = data._get_popolazione_df(base=base)
    source = registry.merge(population, on=cfg.TAG_CODICE_COMUNE, validate="one_to_one")
    weights = source[cfg.TAG_POPOLAZIONE]
    total = int(weights.sum())
    if not total or (weights % 1 != 0).any() or total != meta.get("national_total", total):
        raise ValueError("Invalid population or national total")
    report = dict(year=meta.get("year"), population=total, invalid_geometry_codes={}, warnings=[])
    for name, output, shape, code, prefix in LEVELS:
        files = list((base / shape["path"]).glob("*.shp"))
        if len(files) != 1 or not files[0].name.startswith(prefix):
            raise ValueError(f"Expected one dated {name} layer")
        stamp = files[0].stem.split("_")[0][-8:]
        if report["year"] is None:
            report["year"] = int(stamp[-4:])
        if stamp != f"0101{report['year']}":
            raise ValueError(f"Inconsistent boundary year for {name}")
        frame = pd.read_pickle(base / output["path"])
        layer = gpd.read_file(files[0], ignore_geometry=True, encoding="utf-8")
        ids = layer[next(iter(shape["column_rename"]))].astype(int)
        if not ids.is_unique or set(ids) != set(frame[code]):
            raise ValueError(f"Boundary coverage mismatch for {name}")
        if name == "comuni":
            for col, parent in (("COD_PROV", cfg.TAG_CODICE_PROVINCIA), ("COD_REG", cfg.TAG_CODICE_REGIONE)):
                if not ids.map(registry.set_index(code)[parent]).eq(layer[col]).all():
                    raise ValueError(f"Boundary/registry mismatch in {parent}")
        expected = source.groupby(code)[cfg.TAG_POPOLAZIONE].sum()
        invalid = _check_level(frame, code, expected)
        if name == "comuni":
            for parent in (cfg.TAG_CODICE_PROVINCIA, cfg.TAG_CODICE_REGIONE):
                lookup = registry.set_index(code)[parent]
                if not frame[code].map(lookup).eq(frame[parent]).all():
                    raise ValueError(f"Incorrect municipality assignment to {parent}")
        if invalid:
            report["invalid_geometry_codes"][name] = invalid
            report["warnings"].append(f"{name}: {len(invalid)} invalid geometries retained from source")
        report[name] = len(frame)
    if pd.read_pickle(base / cfg.df_variazioni_mapping["path"]).empty:
        raise ValueError("Empty administrative changes")
    changes = pd.read_pickle(base / cfg.variazioni_amministrative["path"])
    report["last_change_year"] = int(changes.Anno.max())
    if report["last_change_year"] > report["year"]:
        raise ValueError("Administrative changes extend past the reference year")
    if report["last_change_year"] < report["year"]:
        report["warnings"].append("Administrative changes archive ends before the reference year")
    local = (locality_base or base) / "data_sources/localities.csv"
    if local.exists():
        try:
            codes = pd.to_numeric(pd.read_csv(local, usecols=["codice_comune"]).codice_comune,
                                  errors="coerce")
            count = int((~codes.isin(registry[cfg.TAG_CODICE_COMUNE])).sum())
            report["unmatched_locality_rows"] = count
            if count:
                report["warnings"].append("Rebuild the OSM locality index before matching")
        except (OSError, ValueError):
            report["warnings"].append("Could not check the optional OSM index")
    return report


def _publish(base, stage):
    """Keep the previous managed files and roll back interrupted replacements."""
    backup = Path(tempfile.mkdtemp(prefix="backup-", dir=stage.parent))
    moves = []
    try:
        for path in MANAGED:
            active, previous = base / path, backup / path
            active.parent.mkdir(parents=True, exist_ok=True)
            if active.exists():
                previous.parent.mkdir(parents=True, exist_ok=True)
                os.replace(active, previous)
            moves.append((active, previous, stage / path))
            os.replace(stage / path, active)
    except BaseException:
        for active, previous, incoming in reversed(moves):
            if active.exists():
                os.replace(active, incoming)
            if previous.exists():
                os.replace(previous, active)
        shutil.rmtree(backup)
        raise
    if not any(backup.iterdir()):
        backup.rmdir()
        return None
    return str(backup)


def refresh(base, year=None, *, dry_run=False):
    current = date.today().year
    if year is not None and (type(year) is not int or not 1991 <= year <= current):
        raise ValueError(f"Expected a year between 1991 and {current}")
    work = base / ".istat-update"
    work.mkdir(parents=True, exist_ok=True)
    lock = work / "running"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"Update already running or interrupted. Inspect {lock} before retrying.") from exc
    try:
        for candidate in ([year] if year is not None else [current, current - 1]):
            with tempfile.TemporaryDirectory(dir=work) as folder:
                stage = Path(folder)
                try:
                    _build(stage, candidate)
                except Unavailable:
                    if year is not None or candidate != current:
                        raise
                    log.warning("Sources for %s unavailable, trying all sources for %s", current, current-1)
                    continue
                report = validate_snapshot(stage, locality_base=base)
                if candidate != current and year is None:
                    report["warnings"].append(f"Sources for {current} unavailable, selected {candidate}")
                    if (base / cfg.df_comuni["path"]).exists():
                        installed = validate_snapshot(base)
                        if installed["year"] > candidate:
                            raise ValueError("Automatic update would downgrade the installed snapshot")
                report["published"] = not dry_run
                if not dry_run:
                    report["backup"] = _publish(base, stage)
                return report
    finally:
        lock.rmdir()
