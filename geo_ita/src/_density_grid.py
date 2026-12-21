"""Metric point density for spatial analysis and rendering."""
import math
import warnings

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter

from ._coverage import _numbers, _select, _territory
from ._distances import coordinates
from ._spatial_index import project

_CRS = 3035
_MAX_CELLS = 2_000_000


def _positive(value, name):
    if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return float(value)


def _locations(frame, lat, lon, geometry, crs):
    if geometry is not None and (lat or lon):
        raise ValueError("Choose point geometry or coordinate columns.")
    if geometry is None and not lat and not lon and not isinstance(frame, gpd.GeoDataFrame):
        for x, y in (("lon","lat"), ("longitude","latitude"), ("Lon","Lat")):
            if x in frame.columns and y in frame.columns:
                lon, lat = x, y
                break
    if lat or lon:
        if not (lat and lon) or lat == lon:
            raise ValueError("Supply both distinct longitude and latitude columns.")
        frame_xy = project(frame, [lon,lat])
    else:
        frame_xy = frame
        name = geometry or (frame.geometry.name if isinstance(frame, gpd.GeoDataFrame) else "geometry")
        if name not in frame.columns:
            raise ValueError("Provide lon/lat, longitude/latitude or point geometry.")
        series = gpd.GeoSeries(frame[name])
        if not (series.geom_type.eq("Point") | series.isna() | series.is_empty).all():
            raise ValueError("Density requires point geometry.")
    xy, pos, inverse = coordinates(frame_xy, lat, lon, geometry, crs)
    return xy, pos, inverse


def _points(frame, lat, lon, geometry, crs, weights, boundary):
    xy, pos, inverse = _locations(frame, lat, lon, geometry, crs)
    if len(pos) != len(frame):
        warnings.warn(f"Excluded {len(frame)-len(pos)} rows with invalid coordinates.", stacklevel=3)
    values = None if weights is None else _numbers(frame, weights, "weights")[pos]
    # Accumulate duplicates once per location, then select against the union.
    totals = np.bincount(inverse, weights=values, minlength=len(xy))
    keep = _select(xy, boundary)
    if not keep.any():
        raise ValueError("No valid points inside the selected territory.")
    x,y = Transformer.from_crs(4326, _CRS, always_xy=True).transform(*xy[keep].T)
    return np.asarray(x), np.asarray(y), totals[keep]


def _grid(x, y, weights, bounds, method, cell_m, sigma_m, bw_method):
    if method not in ("grid", "smooth"):
        raise ValueError("method must be 'grid' or 'smooth'.")
    if method == "grid" and (sigma_m is not None or bw_method is not None):
        raise ValueError("Smoothing parameters require method='smooth'.")
    if sigma_m is not None and bw_method is not None:
        raise ValueError("Use sigma_m or bw_method, not both.")
    l,b,r,t = bounds
    span = max(r-l,t-b)
    if cell_m is None:
        cell_m = max(1., 10**math.ceil(math.log10(span/800)))
    step = _positive(cell_m, "cell_m")
    if not np.isfinite(span/step) or span/step > _MAX_CELLS:
        raise ValueError("Increase cell_m or select a smaller territory.")
    nx,ny = math.ceil(r/step)-math.floor(l/step), math.ceil(t/step)-math.floor(b/step)
    if nx*ny > _MAX_CELLS or min(nx,ny)<1:
        raise ValueError("Increase cell_m or select a smaller territory.")
    xe = (math.floor(l/step)+np.arange(nx+1))*step
    ye = (math.floor(b/step)+np.arange(ny+1))*step
    # Keep boundary points in the outermost bin despite reprojection round-off.
    values = np.histogram2d(np.clip(x,xe[0],xe[-1]), np.clip(y,ye[0],ye[-1]),
                            bins=(xe,ye), weights=weights)[0].T
    if method == "smooth":
        if bw_method is not None:
            # Convert legacy relative bandwidth to an isotropic metric equivalent.
            if weights.sum() <= 0:
                raise ValueError("bw_method requires positive total weight.")
            w = weights / weights.sum()
            spread = np.sqrt(sum(np.average((p-np.average(p,weights=w))**2,weights=w)
                                 for p in (x,y))/2)
            factor = ((w@w)**(1/6) if bw_method in ("scott","silverman")
                      else _positive(float(bw_method),"bw_method"))
            sigma_m = max(step, spread*factor)
        sigma = 3*step if sigma_m is None else _positive(sigma_m, "sigma_m")
        if sigma/step > 512:
            raise ValueError("Use a coarser cell_m or smaller sigma_m.")
        values = gaussian_filter(values, sigma/step, mode="constant") / (step/1000)**2
    return xe, ye, values



def _columns(xy):
    if xy is None:
        return None, None
    if not isinstance(xy, (tuple, list)) or len(xy) != 2 or not all(xy):
        raise ValueError("Expected xy=(longitude, latitude).")
    return xy[1], xy[0]


class DensityGrid:
    """Reusable EPSG:3035 grid. Totals per cell or Gaussian intensity per km².

    The territory selects source points before smoothing. No edge correction.
    Supply xy=(longitude, latitude) for custom columns, or use point geometry.
    """

    def __init__(self, frame, *, weights=None, territory=None, level="comune",
                 method=None, cell_m=None, sigma_m=None, xy=None, crs=None,
                 geometry_column=None, bw_method=None):
        lat, lon = _columns(xy)
        if method is None:
            method = "smooth" if sigma_m is not None or bw_method is not None else "grid"
        self.method = method
        self.weights = weights
        self.boundary = _territory("Italia" if territory is None else territory, level)
        x, y, w = _points(frame, lat, lon, geometry_column, crs, weights, self.boundary)
        self.land = gpd.GeoSeries([self.boundary], crs=4326).to_crs(_CRS).iloc[0]
        self.x_edges, self.y_edges, self.values = _grid(
            x, y, w, self.land.bounds, method, cell_m, sigma_m, bw_method)
        self.cell_m = float(self.x_edges[1] - self.x_edges[0])
        for array in (self.x_edges, self.y_edges, self.values):
            array.setflags(write=False)

    def sample(self, frame, *, xy=None, crs=None, geometry_column=None):
        """One cell value per input row. Invalid or outside locations yield NaN."""
        lat, lon = _columns(xy)
        points, pos, inverse = _locations(frame, lat, lon, geometry_column, crs)
        inside = _select(points, self.boundary)
        found = np.full(len(points), np.nan)
        if inside.any():
            x, y = Transformer.from_crs(4326, _CRS, always_xy=True).transform(*points[inside].T)
            ix = np.searchsorted(self.x_edges, x, side="right") - 1
            iy = np.searchsorted(self.y_edges, y, side="right") - 1
            ny, nx = self.values.shape
            found[inside] = self.values[np.clip(iy, 0, ny-1), np.clip(ix, 0, nx-1)]
        result = np.full(len(frame), np.nan)
        result[pos] = found[inverse]
        return result
