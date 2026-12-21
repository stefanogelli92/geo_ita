"""Static density maps. Aggregate in a metric equal-area CRS before rendering."""
import math
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, LinearSegmentedColormap
from matplotlib.path import Path
import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
import shapely
from shapely.geometry.polygon import orient

from ._coverage import _numbers, _select, _territory
from ._distances import coordinates
from ._spatial_index import project

_CRS = 3035
_MAX_CELLS = 2_000_000


def _positive(value, name):
    if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return float(value)


def _points(frame, lat, lon, geometry, crs, weights, boundary):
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


def _clip_path(land):
    paths = []
    for polygon in shapely.get_parts(land):
        if polygon.geom_type != "Polygon" or polygon.is_empty:
            continue
        polygon = orient(polygon)
        for ring in [polygon.exterior, *polygon.interiors]:
            paths.append(Path(np.asarray(ring.coords)[:,:2], closed=True))
    return Path.make_compound_path(*paths)


def plot_density_map(
    df0, latitude_column=None, longitude_column=None, geometry_column=None,
    filter_comune=None, filter_provincia=None, filter_regione=None,
    color_column=None, color=None, bw_method=None, log_scale=False, ax=None,
    title=None, title_size=16, save_path=None, add_map_background=False,
    show_plot=True, dpi=150, *, method=None, weights=None, territory=None,
    level="comune", cell_m=None, sigma_m=None, input_crs=None, cmap=None,
    vmin=None, vmax=None, legend_label=None, show_colorbar=True, alpha=1.,
):
    """Draw counts or weights per cell, or smoothed intensity per square km.

    Use lon/lat, longitude/latitude, named columns or point geometry. Supports
    pandas, GeoPandas and Polars coordinate tables. The territory accepts the
    same names, codes and polygons as coverage(). Default extent is Italy.
    Grid cells align to EPSG:3035. Set cell_m explicitly for comparisons.
    method defaults to grid unless a smoothing parameter is supplied.
    smooth applies an isotropic Gaussian to the grid. No edge correction.
    Returns Matplotlib axes for side-by-side maps or a point overlay.
    """
    filters = [(k,v) for k,v in (("comune",filter_comune),("provincia",filter_provincia),
                                 ("regione",filter_regione)) if v is not None]
    if len(filters) + int(territory is not None) > 1:
        raise ValueError("Select one territory or one administrative filter.")
    if filters:
        level,territory = filters[0]
    if color_column is not None and weights is not None:
        raise ValueError("Use weights or its legacy alias color_column.")
    if color is not None and cmap is not None:
        raise ValueError("Use color or cmap.")
    if method is None:
        method = "smooth" if sigma_m is not None or bw_method is not None else "grid"
    weights = color_column if weights is None else weights
    boundary = _territory("Italia" if territory is None else territory, level)
    x,y,w = _points(df0,latitude_column,longitude_column,geometry_column,input_crs,weights,boundary)
    land = gpd.GeoSeries([boundary], crs=4326).to_crs(_CRS).iloc[0]
    xe,ye,values = _grid(x,y,w,land.bounds,method,cell_m,sigma_m,bw_method)
    if log_scale and not np.any(values>0):
        raise ValueError("Log scale requires positive values.")
    low = (values[values>0].min() if log_scale else 0.) if vmin is None else vmin
    high = values.max() if vmax is None else vmax
    if vmax is None and low == high:
        high = low*10 if log_scale else low+1
    if not np.isfinite([low,high]).all() or low >= high or (log_scale and low<=0):
        raise ValueError("Invalid scale limits. Log scale requires positive limits.")
    norm = (LogNorm if log_scale else Normalize)(low,high)
    if cmap is None:
        colors = ["#eff6f6",color] if color else ["#eff6f6","#abe1d3","#39af9d","#086c74","#103452"]
        cmap = LinearSegmentedColormap.from_list("density",colors)
    if ax is None:
        _,ax = plt.subplots(figsize=(7,6),layout="constrained")
    ax._geo_ita_crs = _CRS
    im = ax.imshow(values, origin="lower", extent=(xe[0],xe[-1],ye[0],ye[-1]),
                   interpolation="nearest", cmap=cmap, norm=norm, alpha=alpha,zorder=1)
    outline = land.simplify((xe[1]-xe[0])/30)
    im.set_clip_path(_clip_path(outline), ax.transData)
    gpd.GeoSeries([outline],crs=_CRS).boundary.plot(ax=ax,color="#637e89",linewidth=.75,zorder=2)
    if add_map_background:
        from ._plot import _optional_plot_module
        ctx = _optional_plot_module("contextily","basemap")
        ctx.add_basemap(ax, crs=_CRS, source=ctx.providers.OpenStreetMap.Mapnik, zorder=0)
    if title:
        ax.set_title(title, fontsize=title_size)
    if show_colorbar:
        unit = str(weights) if weights is not None else "Points"
        denominator = "km²" if method=="smooth" else f"{xe[1]-xe[0]:g} m cell"
        ax.figure.colorbar(im,ax=ax,orientation="horizontal",pad=.025,shrink=.8,
                           label=legend_label or f"{unit} / {denominator}")
    ax.set_axis_off()
    if save_path:
        ax.figure.savefig(save_path,bbox_inches="tight",dpi=dpi)
    if show_plot:
        plt.show()
    return ax
