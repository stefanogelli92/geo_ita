"""Metric neighbourhoods on the WGS84 ellipsoid, independent of map projection."""
import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import CRS, Geod, Transformer
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

_GEOD = Geod(ellps="WGS84")
_TO_XYZ = Transformer.from_crs(4979, 4978, always_xy=True)
_TOLERANCE = 1e-6  # metres, for round-off after projection and inverse geodesics
_PAIR_LIMIT = 250_000
_CELL_BLOCK = 250_000


def _xy(df, lat, lon, geometry, crs):
    if geometry is not None or (lat is None and lon is None):
        if geometry is None:
            geometry = df.geometry.name if isinstance(df, gpd.GeoDataFrame) else "geometry"
        series = gpd.GeoSeries(df[geometry])
        declared = getattr(series, "crs", None)
        if crs is not None and declared and CRS.from_user_input(crs) != declared:
            raise ValueError("input_crs conflicts with the CRS of the geometry column")
        crs = declared or crs
        if not (series.geom_type.eq("Point") | series.isna() | series.is_empty).all():
            # Preserve the centroid convention for non-point inputs.
            projected = series.set_crs(crs or 4326).to_crs(3857)
            series = projected.centroid
            crs = series.crs
        series = series.mask(series.is_empty)
        return series.x.to_numpy(), series.y.to_numpy(), crs
    if not lat or not lon:
        raise ValueError("Supply both latitude_column and longitude_column")
    return (pd.to_numeric(df[lon], errors="coerce").to_numpy(dtype=float, na_value=np.nan),
            pd.to_numeric(df[lat], errors="coerce").to_numpy(dtype=float, na_value=np.nan), crs)


def coordinates(df, lat, lon, geometry, crs):
    """Return unique valid (longitude, latitude), source positions, and inverse indices."""
    x, y, crs = _xy(df, lat, lon, geometry, crs)
    finite = np.isfinite(x) & np.isfinite(y)
    if crs is None:
        # Legacy unlabelled Italian UTM / Web Mercator columns. A handful of
        # bad geographic records must not switch the CRS of the entire frame.
        projected = finite & (y >= 3_500_000) & (y <= 6_200_000)
        if finite.any() and projected.sum() >= .8 * finite.sum():
            from geo_ita.src._data_enrichment import _create_geo_dataframe
            sample = np.flatnonzero(projected)
            sample = sample[np.linspace(0, len(sample)-1, min(100, len(sample)), dtype=int)]
            frame = pd.DataFrame({"lat": y[sample], "lon": x[sample]})
            crs = _create_geo_dataframe(frame, lat_tag="lat", long_tag="lon").crs
        else:
            crs = 4326
    crs = CRS.from_user_input(crs)
    if crs != CRS.from_epsg(4326) and finite.any():
        x, y = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
    valid = np.flatnonzero(finite & (np.abs(x) <= 180) & (np.abs(y) <= 90))
    # Keep first occurrence order so group numbering follows the input.
    points = np.column_stack((x[valid], y[valid]))
    if not len(points):
        return points, valid, valid
    codes, _ = pd.factorize(pd.MultiIndex.from_arrays(points.T), sort=False)
    first = np.flatnonzero(~pd.Series(codes).duplicated().to_numpy())
    return points[first], valid, codes


def _xyz(points):
    lon, lat = points.T
    return np.column_stack(_TO_XYZ.transform(lon, lat, np.zeros(len(points))))


def _inside(left, right, i, j, radius):
    return _GEOD.inv(left[i, 0], left[i, 1], right[j, 0], right[j, 1])[2] <= radius + _TOLERANCE


def _pairs(tree, xyz, radius):
    # A straight chord is never longer than the surface path. The 3D index
    # excludes impossible neighbours even across the antimeridian.
    limit = radius + _TOLERANCE
    counts = tree.query_ball_point(xyz, limit, return_length=True)
    offsets = np.cumsum(counts, dtype=np.int64)
    start = 0
    while start < len(xyz):
        previous = offsets[start-1] if start else 0
        end = max(start+1, int(np.searchsorted(offsets, previous+_PAIR_LIMIT, side="right")))
        if offsets[end-1] > previous:
            pairs = cKDTree(xyz[start:end]).sparse_distance_matrix(tree, limit, output_type="ndarray")
            yield pairs["i"] + start, pairs["j"]
        start = end


def groups(points, radius):
    xyz = _xyz(points)
    tree = cKDTree(xyz)
    n = len(points)
    labels = np.arange(n)
    # Merge components incrementally instead of materialising a dense graph.
    for i, j in _pairs(tree, xyz, radius):
        keep = (i < j) & (labels[i] != labels[j])
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        keep = _inside(points, points, i, j, radius)
        u, v = labels[i[keep]], labels[j[keep]]
        graph = csr_matrix((np.ones(len(u), dtype=bool), (u, v)), shape=(n,n))
        _, merged = connected_components(graph, directed=False)
        labels = merged[labels]
        if labels.max() == 0:
            break
    return pd.factorize(labels, sort=False)[0]


def _tiles(points, radius):
    # Optional coarse screen for Italian data. For these latitudes a path
    # <= 10 km cannot cross a full tile in either axis (>= 70 km per degree).
    if radius > 10000 or not ((np.abs(points[:, 1]) <= 48).all() and
                              (np.abs(points[:, 0]) <= 178).all()):
        return None
    step = max(.025, radius / 60000.)
    origin = points.min(axis=0) - 2*step
    indices = np.floor((points-origin)/step).astype(np.intp)
    size = indices.max(axis=0)+3
    if np.prod(size) > 10_000_000:
        return None
    mask = np.zeros(size, dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            mask[indices[:,0]+dx, indices[:,1]+dy] = True
    return mask, origin, step


def population(points, radius, grid):
    tree = cKDTree(_xyz(points))
    result = np.zeros(len(points))
    tiles = _tiles(points, radius)
    for start in range(0, len(grid), _CELL_BLOCK):
        part = grid.iloc[start:start+_CELL_BLOCK]
        x, y, weights = (part[c].to_numpy(dtype=float, na_value=np.nan)
                         for c in ("Lon", "Lat", "Population"))
        ok = (np.abs(x) <= 180) & (np.abs(y) <= 90) & np.isfinite(weights) & (weights != 0)
        if tiles is not None:
            mask, origin, step = tiles
            ix = np.floor((np.where(ok,x,0)-origin[0])/step).astype(np.intp)
            iy = np.floor((np.where(ok,y,0)-origin[1])/step).astype(np.intp)
            ok &= (ix>=0) & (ix<mask.shape[0]) & (iy>=0) & (iy<mask.shape[1])
            ok[ok] = mask[ix[ok],iy[ok]]
        if not ok.any():
            continue
        cells = np.column_stack((x[ok], y[ok]))
        weights = weights[ok]
        for i,j in _pairs(tree, _xyz(cells), radius):
            keep = _inside(cells, points, i, j, radius)
            np.add.at(result, j[keep], weights[i[keep]])
    # The source contains tenths of a resident. Remove accumulation noise
    # before truncating to whole residents, consistent with the public API.
    return np.round(result, 8).astype(np.int64)
