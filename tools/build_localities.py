"""Build a local OSM place-name index by spatially joining ISTAT municipalities."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd

PLACE_TYPES = {"city", "town", "village", "hamlet", "suburb", "quarter",
               "neighbourhood", "isolated_dwelling", "locality"}
NAME_TAGS = ("name", "name:it", "alt_name", "loc_name", "official_name")


def read_pbf(path):
    try:
        import osmium
    except ImportError as exc:
        raise SystemExit("Install the optional builder dependency: pip install osmium") from exc

    class Places(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.rows = []

        def node(self, node):
            if node.tags.get("place") not in PLACE_TYPES or not node.location.valid():
                return
            names = {name.strip() for tag in NAME_TAGS
                     for name in (node.tags.get(tag) or "").split(";") if name.strip()}
            for name in names:
                self.rows.append((name, node.tags["place"], str(node.id),
                                  node.location.lon, node.location.lat))

    handler = Places()
    handler.apply_file(str(path), locations=False)
    frame = pd.DataFrame(handler.rows, columns=["name", "place", "osm_id", "lon", "lat"])
    return gpd.GeoDataFrame(frame, geometry=gpd.points_from_xy(frame.lon, frame.lat), crs=4326)


def build_index(points, municipalities, code_column="codice_comune"):
    if points.crs is None or municipalities.crs is None:
        raise ValueError("Both inputs require a declared CRS.")
    if "name" not in points or code_column not in municipalities:
        raise ValueError("Missing locality name or municipality code.")
    if not points.geometry.geom_type.eq("Point").all():
        raise ValueError("Locality input must contain Point geometries.")
    if not municipalities.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("Municipality input must contain polygon geometries.")
    points = points[points.name.notna() & points.name.astype(str).str.strip().ne("")].copy()
    points = points.reset_index(drop=True)
    points["_point_id"] = points.index
    for column in ("place", "osm_id"):
        if column not in points:
            points[column] = ""
    boundaries = municipalities[[code_column, municipalities.geometry.name]].copy()
    boundaries = boundaries.rename(columns={code_column: "codice_comune"})
    boundaries = boundaries[boundaries.codice_comune.notna()].to_crs(points.crs)
    # Strictly inside; points on a border or overlapping different municipalities
    # are excluded instead of assigned arbitrarily.
    joined = gpd.sjoin(points[["name", "place", "osm_id", "_point_id", points.geometry.name]],
                       boundaries, how="inner", predicate="within")
    joined = joined.drop_duplicates(["_point_id", "codice_comune"])
    joined = joined[joined.groupby("_point_id")["codice_comune"].transform("nunique").eq(1)]
    result = joined[["name", "codice_comune", "place", "osm_id"]].drop_duplicates()
    return result.sort_values(["name", "codice_comune", "osm_id"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pbf", type=Path, help="Local Italy OSM .osm.pbf extract")
    source.add_argument("--points", type=Path, help="Local GeoJSON/GeoPackage of named points")
    parser.add_argument("--boundaries", type=Path, help="Optional municipality vector file; default: existing geo_ita ISTAT data")
    parser.add_argument("--code-column", default="codice_comune")
    parser.add_argument("--output", type=Path, default=Path("geo_ita/data_sources/localities.csv"))
    args = parser.parse_args()
    points = read_pbf(args.pbf) if args.pbf else gpd.read_file(args.points)
    if args.boundaries:
        municipalities = gpd.read_file(args.boundaries)
    else:
        from geo_ita.src import config as cfg
        from geo_ita.src.definition import root_path
        registry_path = root_path / cfg.df_comuni["path"]
        if not registry_path.is_file():
            raise SystemExit("Prepared ISTAT municipality dataset missing. Supply --boundaries or restore df_comuni.pkl.")
        municipalities = pd.read_pickle(registry_path)
        # geo_ita stores municipality geometries in the configured shape CRS.
        if not isinstance(municipalities, gpd.GeoDataFrame):
            municipalities = gpd.GeoDataFrame(municipalities, geometry="geometry", crs=cfg.SHAPE_CRS)
        elif municipalities.crs is None:
            municipalities = municipalities.set_crs(cfg.SHAPE_CRS)
    result = build_index(points, municipalities, args.code_column)
    if result.empty:
        raise SystemExit("No locality matched a municipality; check inputs. No output written.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    tmp.replace(args.output)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "locality_source": str(args.pbf or args.points),
        "boundary_source": str(args.boundaries or "local geo_ita ISTAT dataset"),
        "rows": len(result),
        "coverage": "named place nodes only" if args.pbf else "supplied point features",
        "attribution": "OpenStreetMap contributors (ODbL) for OSM input; ISTAT for official boundaries",
    }
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(result):,} locality aliases to {args.output}")


if __name__ == "__main__":
    main()
