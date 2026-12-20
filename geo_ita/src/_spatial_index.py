"""Candidate generation shared by all cross-table proximity operations."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ._distances import _GEOD, _TOLERANCE, _PAIR_LIMIT, _xyz, coordinates


def project(frame, columns):
    columns = list(dict.fromkeys(columns))
    if isinstance(frame, pd.DataFrame):
        if not frame.columns.is_unique:
            raise ValueError("Duplicate column names")
        return frame[columns].reset_index(drop=True)
    if type(frame).__module__.split(".")[0] == "polars":
        import polars as pl
        if isinstance(frame, pl.DataFrame):
            return pd.DataFrame({c: frame[c].to_numpy() if frame[c].null_count() == 0
                                 else pd.Series(frame[c].to_list(), dtype=object) for c in columns})
    raise TypeError("Expected a pandas or Polars DataFrame")


def extract(frame, xy, crs):
    if xy is None:
        xy = ("longitude", "latitude") if "longitude" in frame.columns else ("lon", "lat")
    if not isinstance(xy, (tuple, list)) or len(xy) != 2 or xy[0] == xy[1]:
        raise ValueError("Expected two distinct columns (longitude, latitude)")
    points, pos, inverse = coordinates(project(frame, xy), xy[1], xy[0], None, crs or 4326)
    return points[inverse], pos


class SpatialIndex:
    """Reusable snapshot of target records. xy is (longitude, latitude) or (x, y)."""

    def __init__(self, targets, *, xy=None, crs=None):
        self._points, self._pos = extract(targets, xy, crs)
        self._tree = cKDTree(_xyz(self._points))
        self._frame = targets.copy(deep=True) if isinstance(targets, pd.DataFrame) else targets.clone()

    @property
    def invalid_count(self):
        return len(self._frame) - len(self._pos)

    def _distance(self, src, i, j):
        dest = self._points
        return _GEOD.inv(src[i, 0], src[i, 1], dest[j, 0], dest[j, 1])[2]

    def _batches(self, points, k, radius):
        """Yield slices of valid sources and distance-ordered matches per slice."""
        n = len(self._pos)
        k = min(n, k) if k is not None else None
        size = min(8192, max(1, _PAIR_LIMIT // (k or 1)))
        for start in range(0, len(points), size):
            src = points[start:start+size]
            xyz = _xyz(src)
            bound = np.full(len(src), radius, dtype=float)
            if k:
                # The largest ellipsoid distance among k chord neighbours bounds
                # the true kth distance. Refine all chords inside that bound.
                seeds = self._tree.query(xyz, k=k)[1].reshape(-1)
                ds = self._distance(src, np.repeat(np.arange(len(src)), k), seeds)
                bound = np.minimum(bound, ds.reshape(-1, k).max(axis=1))
            bound += _TOLERANCE
            counts = self._tree.query_ball_point(xyz, bound, return_length=True)
            offsets = counts.cumsum()
            a = 0
            while a < len(src):
                cap = (offsets[a-1] if a else 0) + _PAIR_LIMIT
                b = max(a+1, int(np.searchsorted(offsets, cap, side="right")))
                hits = self._tree.query_ball_point(xyz[a:b], bound[a:b], return_sorted=False)
                i = np.repeat(np.arange(b-a), counts[a:b])
                j = np.concatenate(hits).astype(np.intp, copy=False)
                d = self._distance(src[a:b], i, j)
                take = d <= radius + _TOLERANCE
                i, j, d = i[take], j[take], d[take]
                order = np.lexsort((j, d, i))
                i, j, d = i[order], j[order], d[order]
                offsets_i = np.bincount(i, minlength=b-a).cumsum()
                rank = np.arange(len(i)) + 1 - np.r_[0, offsets_i[:-1]][i]
                if k:
                    keep = rank <= k
                    i, j, d, rank = i[keep], j[keep], d[keep], rank[keep]
                yield slice(start+a, start+b), i, self._pos[j], d, rank
                a = b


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
