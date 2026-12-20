"""Network coverage of locations, population cells and Italian territories."""
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from ._distances import _GEOD, _TOLERANCE
from ._spatial_index import SpatialIndex, extract, project, _return


@dataclass(frozen=True)
class CoverageResult:
    """Network summary, source statistics, optional target details and zones."""
    summary: dict
    by_source: Any
    by_target: Any = None
    geometries: Any = None


def _numbers(frame, value, label):
    if isinstance(value, str):
        if value not in frame.columns:
            raise ValueError(f"Unknown {label} column: {value}")
        col = project(frame, [value])[value]
        if pd.api.types.is_bool_dtype(col):
            raise ValueError(f"{label} must be numeric")
        v = pd.to_numeric(col, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    elif isinstance(value, Real) and not isinstance(value, bool):
        v = np.full(len(frame), float(value))
    else:
        raise ValueError(f"Expected a number or a column for {label}")
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError(f"{label} must be finite and non-negative")
    return v


def _territory(value, level):
    if isinstance(value, (gpd.GeoDataFrame, gpd.GeoSeries)):
        if value.crs is None:
            raise ValueError("Supply the CRS of the territory")
        series = value.geometry.to_crs(4326)
    else:
        from geo_ita.data import get_df_comuni, get_df_province, get_df_regioni
        from .config import SHAPE_CRS
        loaders = dict(comune=get_df_comuni, provincia=get_df_province, regione=get_df_regioni)
        if level not in loaders:
            raise ValueError("level must be comune, provincia or regione")
        if isinstance(value, str) and value.strip().casefold() == "italia":
            frame = get_df_regioni()
        else:
            df = loaders[level]()
            names = value if isinstance(value, (list, tuple)) else [value]
            rows = []
            for name in names:
                key = str(name).strip().casefold()
                if key.isdigit():
                    hit = df["codice_" + level].eq(int(key))
                else:
                    hit = df["denominazione_" + level].str.strip().str.casefold().eq(key)
                    if level == "provincia":
                        hit |= df.sigla.str.casefold().eq(key)
                if hit.sum() != 1:
                    raise ValueError(f"Unknown or ambiguous {level}: {name!r}. Use an ISTAT code.")
                rows.append(df.index[hit][0])
            frame = df.loc[rows]
        series = gpd.GeoSeries(frame.geometry, crs=SHAPE_CRS).to_crs(4326)
    if (series.empty or series.isna().any() or series.is_empty.any() or
            not series.geom_type.isin(["Polygon", "MultiPolygon"]).all()):
        raise ValueError("Expected non-empty polygon boundaries")
    clean = [g if g.is_valid else shapely.make_valid(g).buffer(0) for g in series]
    polygon = shapely.union_all(clean)
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError("Territory has no usable area")
    shapely.prepare(polygon)
    return polygon


def _summary(mode, unit, total, covered, exclusive):
    covered = min(total, covered)
    exclusive = min(covered, exclusive)
    return dict(mode=mode, unit=unit, total=total, covered=covered,
                uncovered=max(0., total-covered), exclusive=exclusive,
                overlap=max(0., covered-exclusive),
                coverage_pct=100*covered/total if total else None)


def _area(points, radii, polygon, keep, vertices):
    if isinstance(vertices, bool) or not isinstance(vertices, Integral) or vertices < 16:
        raise ValueError("vertices must be an integer >= 16")
    # European equal-area projection. The circles themselves are geodesic.
    project_area = Transformer.from_crs(4326, 3035, always_xy=True).transform
    land = shapely.transform(polygon, lambda xy: np.column_stack(project_area(*xy.T)))
    if not land.is_valid:
        land = land.buffer(0)
    if not np.isfinite(land.area) or land.area <= 0:
        raise ValueError("Invalid projected territory")
    angles = np.arange(vertices) * (360. / vertices)
    # A path from the bounding-box centre along a meridian and parallel
    # gives a conservative upper bound for any point inside an Italian area.
    xmin, ymin, xmax, ymax = polygon.bounds
    cx, cy = (xmin + xmax)/2, (ymin + ymax)/2
    extent = 112000 * ((xmax - xmin) + (ymax - ymin)) / 2
    footprints = []
    for (x, y), radius in zip(points, radii):
        distance = _GEOD.inv(cx, cy, x, y)[2]
        if radius >= distance + extent:
            footprints.append(land)
            continue
        if radius == 0 or distance > radius + extent:
            footprints.append(shapely.Polygon())
            continue
        lon, lat, _ = _GEOD.fwd(np.full(vertices, x), np.full(vertices, y),
                                angles, np.full(vertices, radius))
        disk = shapely.Polygon(np.column_stack(project_area(lon, lat)))
        if not disk.is_valid or not np.isfinite(disk.area):
            raise ValueError("Invalid service circle. Check the source CRS and radius.")
        footprints.append(land.intersection(disk))
    tree = shapely.STRtree(footprints)
    exclusive = []
    for i, area in enumerate(footprints):
        others = [footprints[j] for j in tree.query(area, predicate="intersects") if j != i]
        exclusive.append(area.difference(shapely.union_all(others)) if others else area)
    network = shapely.union_all(footprints)
    single = shapely.union_all(exclusive)
    summary = _summary("area", "km2", land.area/1e6, network.area/1e6, single.area/1e6)
    zones = None
    if keep:
        zones = gpd.GeoDataFrame(
            {"zone": ["exclusive", "overlap", "uncovered"]},
            geometry=[single, network.difference(single), land.difference(network)], crs=3035)
        zones["area_km2"] = zones.area / 1e6
    return summary, shapely.area(footprints)/1e6, shapely.area(exclusive)/1e6, zones


def _select(points, polygon):
    if polygon is None:
        return np.ones(len(points), bool)
    x, y = points.T
    left, bottom, right, top = polygon.bounds
    ok = (x >= left) & (x <= right) & (y >= bottom) & (y <= top)
    ok[ok] = shapely.intersects_xy(polygon, x[ok], y[ok])
    return ok


def _cells(grid, polygon):
    if grid is None:
        from geo_ita.data import get_high_resolution_population_density_df
        grid = get_high_resolution_population_density_df()
    if isinstance(grid, (str, bytes)) or hasattr(grid, "__fspath__"):
        chunks = pd.read_csv(grid, chunksize=250000)
    else:
        chunks = (grid[i:i+250000] for i in range(0, len(grid), 250000))
    for chunk in chunks:
        if "ita_general_2020" in chunk.columns:
            # Same precision and rounding as the geo_ita HDX cache.
            raw = project(chunk, ["longitude", "latitude", "ita_general_2020"])
            xy = raw[["longitude", "latitude"]].to_numpy(dtype="float32").astype(float)
            w = np.round(_numbers(raw, "ita_general_2020", "population") * 10) / 10
        else:
            xy = project(chunk, ["Lon", "Lat"]).to_numpy(dtype=float)
            w = _numbers(chunk, "Population", "population")
        if not ((np.abs(xy) <= [180, 90]).all()):
            raise ValueError("Invalid population coordinates")
        take = _select(xy, polygon) & (w > 0)
        if take.any():
            yield xy[take], w[take], None


def _points(index, radii, chunks, mode, unit, details):
    # All targets in a chunk are in the denominator, even when no facility serves them.
    n = len(index._frame)
    counts = np.zeros(n, dtype=np.int64)
    unique = counts.copy()
    value = np.zeros(n)
    only = value.copy()
    total = covered = exclusive = 0.
    nt = nc = ne = 0
    limit = radii[index._pos].max(initial=0.)
    for xy, w, rows in chunks:
        for part, i, j, d, _ in index._batches(xy, None, limit):
            use = d <= radii[j] + _TOLERANCE
            i, j, d = i[use], j[use], d[use]
            weights = w[part]
            hits = np.bincount(i, minlength=len(weights))
            served = hits > 0
            one = hits == 1
            total += weights.sum()
            covered += weights[served].sum()
            exclusive += weights[one].sum()
            nt += len(weights)
            nc += int(served.sum())
            ne += int(one.sum())
            np.add.at(counts, j, 1)
            np.add.at(value, j, weights[i])
            np.add.at(unique, j[one[i]], 1)
            np.add.at(only, j[one[i]], weights[i[one[i]]])
            if details is not None:
                rows_part = rows[part]
                details["source_count"][rows_part] = hits
                details["status"][rows_part] = np.where(served, "covered", "uncovered")
                # Distance ordering is preserved when a shorter radius excludes a site.
                first = np.flatnonzero(np.r_[True, i[1:] != i[:-1]]) if len(i) else []
                details["source_row"][rows_part[i[first]]] = j[first]
                details["distance_m"][rows_part[i[first]]] = d[first]
    if mode == "population":
        total, covered, exclusive = np.round([total, covered, exclusive], 8)
    summary = _summary(mode, unit, float(total), float(covered), float(exclusive))
    summary.update(target_count=nt, covered_count=nc, exclusive_count=ne, overlap_count=nc-ne,
                   count_pct=100*nc/nt if nt else None)
    return summary, value, only, counts, unique


def coverage(sources, targets=None, *, radius, mode="targets", weights=None, territory=None,
             level="comune", grid=None, source_xy=None, target_xy=None, source_crs=None,
             target_crs=None, return_geometry=False, vertices=360):
    """Measure network coverage once per target, population cell or unit of area.

    Distances in metres. radius is a scalar or source column. Population mode
    uses the optional HDX grid if no grid is supplied. See docs/coverage.md.
    """
    if weights is not None and not isinstance(weights, str):
        raise ValueError("weights must name a target column")
    if mode not in ("area", "population", "targets"):
        raise ValueError("Expected area, population or targets")
    if mode == "targets" and targets is None:
        raise ValueError("Provide a target table")
    if mode != "targets" and any(v is not None for v in (targets, weights, target_xy, target_crs)):
        raise ValueError("Target parameters require targets mode")
    if mode != "targets" and territory is None:
        raise ValueError("Specify a territory or 'Italia' for the whole country")
    if grid is not None and mode != "population":
        raise ValueError("grid requires population mode")
    if return_geometry and mode != "area":
        raise ValueError("return_geometry requires area mode")
    if isinstance(sources, SpatialIndex):
        if source_xy is not None or source_crs is not None:
            raise ValueError("Set source coordinates on the index")
        index = sources
    else:
        index = SpatialIndex(sources, xy=source_xy, crs=source_crs)
    frame = index._frame
    radii = _numbers(frame, radius, "radius")
    polygon = _territory(territory, level) if territory is not None else None
    pos = index._pos
    valid = np.zeros(len(frame), bool)
    valid[pos] = True
    stats = pd.DataFrame(dict(source_row=np.arange(len(frame)), radius_m=radii,
                              status=np.where(valid, "valid", "invalid_source")))
    table = zones = details = None
    if mode == "area":
        summary, gross, single, zones = _area(index._points, radii[pos], polygon, return_geometry, vertices)
        stats.loc[pos, "covered"] = gross
        stats.loc[pos, "exclusive"] = single
    else:
        if mode == "population":
            chunks = _cells(grid, polygon)
            unit = "residents"
        else:
            xy, ids = extract(targets, target_xy, target_crs)
            mask = _select(xy, polygon)
            w = np.ones(len(targets)) if weights is None else _numbers(targets, weights, "weights")
            rows = ids[mask]
            chunks = [(xy[mask], w[rows], rows)]
            unit = "targets" if weights is None else str(weights)
            details = dict(target_row=np.arange(len(targets)), weight=w,
                           status=np.full(len(targets), "invalid_target", dtype=object),
                           source_count=np.full(len(targets), -1), source_row=np.full(len(targets), -1),
                           distance_m=np.full(len(targets), np.nan),
                           nearest_distance_m=np.full(len(targets), np.nan))
            if len(pos):
                for part, i, _, d, _ in index._batches(xy[mask], 1, np.inf):
                    details["nearest_distance_m"][rows[part][i]] = d
            details["status"][ids] = "outside"
        summary, gross, single, count, unique = _points(index, radii, chunks, mode, unit, details)
        stats["covered"] = np.where(valid, gross, np.nan)
        stats["exclusive"] = np.where(valid, single, np.nan)
        for key, values in [("covered_count", count), ("exclusive_count", unique),
                            ("shared_count", count-unique)]:
            stats[key] = pd.Series(values, dtype="Int64").mask(~valid)
        if details is not None:
            summary.update(invalid_targets=len(targets)-len(ids), outside_targets=len(ids)-len(rows))
            table = pd.DataFrame(details)
            for key in ["source_count", "source_row"]:
                table[key] = table[key].astype("Int64").mask(table[key].eq(-1))
            table = _return(table, targets)
    summary["invalid_sources"] = index.invalid_count
    stats["shared"] = (stats.covered - stats.exclusive).clip(lower=0)
    return CoverageResult(summary, _return(stats, frame), table, zones)
