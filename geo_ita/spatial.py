"""Offline cross-table proximity on the WGS84 ellipsoid. Distances are metres."""
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .src._distances import _TOLERANCE
from .src._spatial_index import SpatialIndex, extract, project

__all__ = ["SpatialIndex", "nearest", "within_distance", "aggregate_nearby"]


def _metres(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError("Distances must be finite non-negative metres")
    return float(value)


def _prepare(sources, targets, source_xy, target_xy, source_crs, target_crs):
    points, pos = extract(sources, source_xy, source_crs)
    if isinstance(targets, SpatialIndex):
        if target_xy is not None or target_crs is not None:
            raise ValueError("Set target coordinates and CRS when building the index")
        index = targets
    else:
        index = SpatialIndex(targets, xy=target_xy, crs=target_crs)
    return points, pos, index


def _return(frame, sources):
    frame = frame.reset_index(drop=True)
    if isinstance(sources, pd.DataFrame):
        return frame
    import polars as pl
    columns = []
    for key, series in frame.items():
        dtype = pl.Int64 if pd.api.types.is_integer_dtype(series) else (
            pl.Float64 if pd.api.types.is_float_dtype(series) else pl.String)
        values = series.astype(object).where(series.notna(), None).tolist()
        columns.append(pl.Series(key, values, dtype=dtype))
    return pl.DataFrame(columns)


def _links(sources, targets, k, radius, source_xy, target_xy, source_crs, target_crs):
    points, pos, index = _prepare(sources, targets, source_xy, target_xy, source_crs, target_crs)
    matched = np.zeros(len(sources), dtype=bool)
    frames = []
    for part, i, j, d, rank in index._batches(points, k, radius):
        if len(i):
            ids = pos[part][i]
            matched[ids] = True
            frames.append(pd.DataFrame(dict(source_row=ids, target_row=j, distance_m=d,
                                            rank=rank, status="matched")))
    missing = np.flatnonzero(~matched)
    status = np.full(len(sources), "invalid_source", dtype=object)
    status[pos] = "no_match"
    frames.append(pd.DataFrame(dict(source_row=missing, target_row=-1, distance_m=np.nan,
                                    rank=-1, status=status[missing])))
    result = pd.concat(frames, ignore_index=True).sort_values("source_row", kind="stable")
    for col in ("target_row", "rank"):
        result[col] = result[col].astype("Int64").mask(result[col].eq(-1))
    return _return(result, sources)


def nearest(sources, targets, *, k=1, max_distance=None, source_xy=None, target_xy=None,
            source_crs=None, target_crs=None):
    """Up to k targets per source, closest first. Ties follow target row order."""
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
        raise ValueError("k must be a positive integer")
    limit = np.inf if max_distance is None else _metres(max_distance)
    return _links(sources, targets, int(k), limit, source_xy, target_xy, source_crs, target_crs)


def within_distance(sources, targets, *, radius, source_xy=None, target_xy=None,
                    source_crs=None, target_crs=None):
    """All pairs within radius, with one placeholder for each unmatched source."""
    return _links(sources, targets, None, _metres(radius), source_xy, target_xy, source_crs, target_crs)


def aggregate_nearby(sources, targets, *, radius, aggregation=None, bands=False,
                     source_xy=None, target_xy=None, source_crs=None, target_crs=None):
    """One summary per source and radius. Set bands=True for disjoint distance bands.

    aggregation maps target columns to count, sum, mean, min, max or lists thereof.
    match_count counts all matching rows, including rows with missing values.
    """
    if not isinstance(bands, bool):
        raise TypeError("bands must be boolean")
    radii = [_metres(r) for r in radius] if isinstance(radius, (tuple, list, np.ndarray)) else [_metres(radius)]
    if not radii or any(b <= a for a, b in zip(radii, radii[1:])):
        raise ValueError("Supply strictly increasing radii")
    points, pos, index = _prepare(sources, targets, source_xy, target_xy, source_crs, target_crs)
    fields = {} if aggregation is None else aggregation
    if not isinstance(fields, dict):
        raise TypeError("aggregation must be a column-to-operation dictionary")
    measures = project(index._frame, fields)
    ops = {}
    for col, functions in fields.items():
        funcs = [functions] if isinstance(functions, str) else functions
        if not isinstance(funcs, (list, tuple)) or not funcs:
            raise ValueError("Provide at least one operation per field")
        for op in funcs:
            if op not in ("sum", "count", "mean", "min", "max") or f"{col}_{op}" in ops:
                raise ValueError(f"Unsupported or duplicate aggregation: {col} {op}")
            if op != "count":
                measures[col] = pd.to_numeric(measures[col], errors="raise")
            ops[f"{col}_{op}"] = (col, op)
    rows = len(sources) * len(radii)
    counts = np.zeros(rows, dtype=np.int64)
    results = {key: np.full(rows, 0. if op in ("count", "sum") else np.nan)
               for key, (_, op) in ops.items()}
    for part, i, j, d, _ in index._batches(points, None, radii[-1]):
        if not len(i):
            continue
        slots = np.searchsorted(np.array(radii) + _TOLERANCE, d)
        for t in range(len(radii)):
            keep = slots == t if bands else slots <= t
            ids = pos[part][i[keep]] * len(radii) + t
            np.add.at(counts, ids, 1)
            if ops and len(ids):
                table = measures.iloc[j[keep]].groupby(ids, sort=False).agg(**ops)
                for key in ops:
                    results[key][table.index] = table[key].to_numpy(dtype=float, na_value=np.nan)
    src = np.repeat(np.arange(len(sources)), len(radii))
    invalid = np.ones(len(sources), dtype=bool)
    invalid[pos] = False
    invalid = invalid[src]
    out = pd.DataFrame(dict(source_row=src, radius_m=np.tile(radii, len(sources)),
                            match_count=counts, status=np.where(invalid, "invalid_source",
                            np.where(counts, "matched", "no_match"))))
    out["match_count"] = out.match_count.astype("Int64").mask(invalid)
    for key, values in results.items():
        values[invalid] = np.nan
        out[key] = pd.array(values, dtype="Int64") if ops[key][1] == "count" else values
    return _return(out, sources)
