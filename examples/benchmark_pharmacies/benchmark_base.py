"""Public-data proxy for enterprise geographic data quality.

Run from the repository root. Read-only inputs, local outputs, no network calls.
An independent ISTAT audit can be run without importing geo_ita.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer


def normalize(value):
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value).casefold())
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in text if not unicodedata.combining(c)))


def code(value):
    if pd.isna(value):
        return None
    text = str(value).strip().removesuffix(".0")
    return text.zfill(6) if text.isdigit() else None


def read_pharmacies(path, as_of):
    raw = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False)
    start = pd.to_datetime(raw.data_inizio_validita, format="%d/%m/%Y", errors="coerce")
    end = pd.to_datetime(raw.data_fine_validita, format="%d/%m/%Y", errors="coerce")
    active = raw.loc[(start <= as_of) & (raw.data_fine_validita.eq("-") | (end >= as_of))].copy()
    # Do not silently deduplicate active historical records.
    active.insert(0, "row_id", active.index)
    active = active.reset_index(drop=True)
    for source, target in [("latitudine", "latitude"), ("longitudine", "longitude")]:
        active[target] = pd.to_numeric(active[source].str.replace(",", ".", regex=False), errors="coerce")
    active["declared_code"] = active.cod_comune.map(code)
    return raw, active


def read_registry(path):
    frame = pd.read_excel(path, dtype=str, keep_default_na=False)
    result = pd.DataFrame({
        "code": frame["Codice Comune formato alfanumerico"].map(code),
        "name": frame["Denominazione in italiano"],
        "multilingual": frame["Denominazione (Italiana e straniera)"],
        "other": frame["Denominazione altra lingua"],
        "province": frame["Sigla automobilistica"],
        "old_code": frame["Codice Comune numerico con 107 Province (dal 2017 al 2025)"].map(code),
    })
    if result.code.isna().any() or not result.code.is_unique:
        raise ValueError("Reference municipality codes are missing or duplicated.")
    return result


def build_lookup(registry):
    aliases = {}
    code_names = set()
    for r in registry.itertuples(index=False):
        for name in (r.name, r.multilingual, r.other):
            n = normalize(name)
            if n:
                aliases.setdefault((n, r.province), set()).add(r.code)
                code_names.add((r.code, n))
    return aliases, code_names


def lookup_code(aliases, name, province):
    candidates = aliases.get((normalize(name), str(province).strip().upper()), set())
    return next(iter(candidates)) if len(candidates) == 1 else None


def read_boundaries(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist()
                       if n.lower().endswith(".shp") and Path(n).name.lower().startswith("com")]
        if len(members) != 1:
            raise ValueError("Expected exactly one municipality shapefile in the archive.")
        shapes = gpd.read_file(f"zip://{path.resolve()}!{members[0]}")
    else:
        shapes = gpd.read_file(path)
    if shapes.crs is None:
        raise ValueError("Unknown boundary CRS.")
    shapes = shapes.to_crs(32632)
    shapes["geometry"] = shapes.geometry.make_valid()
    shapes["code"] = shapes["PRO_COM_T"].map(code)
    if not shapes.code.is_unique:
        shapes = shapes.dissolve(by="code", as_index=False)
    return shapes.reset_index(drop=True)


def independent_audit(active, registry, shapes):
    result = active.copy()
    aliases, code_names = build_lookup(registry)
    by_code = registry.set_index("code")
    result["reference_name"] = result.declared_code.map(by_code.name)
    result["code_current"] = result.declared_code.isin(by_code.index)
    result["old_code_in_reference"] = (~result.code_current) & result.declared_code.isin(registry.old_code.dropna())
    result["name_disagrees"] = result.code_current & pd.Series([
        (c, normalize(n)) not in code_names for c, n in zip(result.declared_code, result.comune)
    ], index=result.index)
    result["baseline_code"] = [lookup_code(aliases, n, p) for n, p in zip(result.comune, result.sigla_provincia)]
    result["valid_coordinates"] = result.latitude.between(-90, 90) & result.longitude.between(-180, 180)
    valid = result.loc[result.valid_coordinates]
    transform = Transformer.from_crs(4326, 32632, always_xy=True)
    x, y = transform.transform(valid.longitude.to_numpy(), valid.latitude.to_numpy())
    points = shapely.points(x, y)
    polygons = shapes.geometry.to_numpy()
    tree = shapely.STRtree(polygons)
    pairs = tree.query(points, predicate="within")
    counts = np.bincount(pairs[0], minlength=len(points))
    hits = np.full(len(points), -1)
    hits[pairs[0]] = pairs[1]
    result["spatial_code"] = pd.Series(None, index=result.index, dtype=object)
    result["spatial_name"] = pd.Series(None, index=result.index, dtype=object)
    matched = counts == 1
    result.loc[valid.index[matched], "spatial_code"] = shapes.iloc[hits[matched]].code.to_numpy()
    result.loc[valid.index[matched], "spatial_name"] = shapes.iloc[hits[matched]].COMUNE.to_numpy()
    result["distance_m"] = np.nan
    geometry_by_code = dict(zip(shapes.code, polygons))
    result.loc[valid.index, "distance_m"] = [
        shapely.distance(point, geometry_by_code[c]) if c in geometry_by_code else np.nan
        for point, c in zip(points, valid.declared_code)
    ]
    return result, aliases


def classification_metrics(expected, prediction):
    eligible = expected.notna()
    predicted = prediction.notna()
    correct = eligible & predicted & expected.eq(prediction)
    incorrect = eligible & predicted & ~expected.eq(prediction)
    total = int(eligible.sum())
    n_correct, n_incorrect = int(correct.sum()), int(incorrect.sum())
    return {"eligible": total, "correct": n_correct, "incorrect": n_incorrect,
            "unresolved": total - n_correct - n_incorrect,
            "coverage": (n_correct + n_incorrect) / total if total else None,
            "accuracy_on_resolved": n_correct / (n_correct + n_incorrect) if n_correct + n_incorrect else None,
            "correct_share": n_correct / total if total else None}


def aggregate_unique(result, value, row_ids):
    # Multiple conflicting results are abstentions, not silently chosen matches.
    def unique(series):
        choices = set(series.dropna())
        return next(iter(choices)) if len(choices) == 1 else None
    return result.groupby("row_id")[value].agg(unique).reindex(row_ids).reset_index(drop=True)


def run_geo_ita(result, aliases, localities_path, similarity):
    # Support 'python examples/benchmark_pharmacies.py' from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from geo_ita.data import get_df_comuni
    from geo_ita.data_enrichment import AddGeographicalInfo, get_city_from_coordinates

    local_registry = get_df_comuni()
    local_codes = set(local_registry["codice_comune"].map(code).dropna())
    inputs = result[["row_id", "comune", "sigla_provincia"]].copy()

    def match_stage(localities=False, fuzzy=False):
        matcher = AddGeographicalInfo(inputs.copy())
        matcher.set_comuni_tag("comune")
        matcher.set_province_tag("sigla_provincia")
        matcher.run_simple_match()
        if localities:
            matcher.run_find_frazioni_local(localities_path)
        if fuzzy and matcher.get_n_not_matched():
            matcher.run_similarity_match()
            # Evaluation only; no source is modified or suggestions committed.
            matcher.accept_similarity_result()
        output = matcher.get_result()
        output["prediction"] = output["codice_comune"].map(code)
        return aggregate_unique(output, "prediction", result.row_id)

    result["geo_ita_simple"] = match_stage()
    if localities_path is not None:
        result["geo_ita_localities"] = match_stage(localities=True)
    if similarity:
        result["geo_ita_similarity"] = match_stage(localities=localities_path is not None, fuzzy=True)

    valid = result.loc[result.valid_coordinates, ["row_id", "latitude", "longitude"]].copy()
    result["geo_ita_spatial"] = None
    if not valid.empty:
        output = get_city_from_coordinates(valid, latitude_column="latitude", longitude_column="longitude")
        output["prediction"] = [
            lookup_code(aliases, n, p) for n, p in zip(output.denominazione_comune, output.sigla)
        ]
        result["geo_ita_spatial"] = aggregate_unique(output, "prediction", result.row_id)
    return local_codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pharmacies", type=Path, required=True)
    parser.add_argument("--istat", type=Path, required=True)
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--as-of", default="2026-12-18")
    parser.add_argument("--out", type=Path, default=Path("benchmark_output/pharmacies"))
    parser.add_argument("--run-geo-ita", action="store_true")
    parser.add_argument("--localities", type=Path, help="Optional offline locality index CSV")
    parser.add_argument("--similarity", action="store_true", help="Evaluate fuzzy suggestions separately")
    args = parser.parse_args()
    if (args.localities or args.similarity) and not args.run_geo_ita:
        parser.error("--localities and --similarity require --run-geo-ita")
    if args.localities and not args.localities.is_file():
        parser.error("Locality index file not found")
    if args.out.exists() and any((args.out / n).exists() for n in ("summary.json", "rows.csv", "matching_metrics.csv")):
        parser.error("Output already exists. Select a fresh --out directory.")
    raw, active = read_pharmacies(args.pharmacies, pd.Timestamp(args.as_of))
    registry = read_registry(args.istat)
    shapes = read_boundaries(args.boundaries)
    start = time.perf_counter()
    result, aliases = independent_audit(active, registry, shapes)
    d = result.distance_m
    summary = {
        "as_of": args.as_of, "all_records": len(raw), "active_records": len(result),
        "active_ids": int(result.cod_farmacia.nunique()), "reference_municipalities": len(registry),
        "boundary_municipalities": len(shapes), "missing_coordinates": int((result.latitude.isna() | result.longitude.isna()).sum()),
        "invalid_coordinates": int((~result.valid_coordinates).sum()),
        "no_current_code": int((~result.code_current).sum()),
        "old_code_in_reference": int(result.old_code_in_reference.sum()),
        "name_disagrees_with_valid_code": int(result.name_disagrees.sum()),
        "coordinate_and_declared_polygon_available": int(d.notna().sum()),
        "outside_declared_polygon": int(d.gt(0).sum()),
        "outside_over_1km": int(d.gt(1000).sum()), "outside_over_10km": int(d.gt(10000).sum()),
        "audit_seconds": round(time.perf_counter() - start, 3),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (args.pharmacies, args.istat, args.boundaries)},
    }
    expected = result.declared_code.where(result.code_current)
    metrics = [{"method": "normalized_name_and_province", **classification_metrics(expected, result.baseline_code)}]
    if args.run_geo_ita:
        start = time.perf_counter()
        local_codes = run_geo_ita(result, aliases, args.localities, args.similarity)
        summary["geo_ita_seconds"] = round(time.perf_counter() - start, 3)
        summary["geo_ita_local_registry_codes"] = len(local_codes)
        summary["reference_codes_missing_locally"] = len(set(registry.code) - local_codes)
        summary["local_codes_missing_in_reference"] = len(local_codes - set(registry.code))
        for column in ("geo_ita_simple", "geo_ita_localities", "geo_ita_similarity"):
            if column in result:
                metrics.append({"method": column, **classification_metrics(expected, result[column])})
        metrics.append({"method": "geo_ita_spatial_vs_istat_polygon",
                        **classification_metrics(result.spatial_code, result.geo_ita_spatial)})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(metrics).to_csv(args.out / "matching_metrics.csv", index=False)
    # Export only useful geographic fields, not ownership or tax identifiers.
    keep = ["row_id", "cod_farmacia", "comune", "sigla_provincia", "regione", "frazione", "cap",
            "indirizzo", "data_inizio_validita", "data_fine_validita", "latitudine", "longitudine",
            "declared_code", "reference_name", "code_current", "old_code_in_reference", "name_disagrees",
            "valid_coordinates", "baseline_code", "spatial_code", "spatial_name", "distance_m"]
    keep += [c for c in result if c.startswith("geo_ita_")]
    result[keep].to_csv(args.out / "rows.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
