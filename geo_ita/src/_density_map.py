"""Static density maps. Aggregate in a metric equal-area CRS before rendering."""
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, LinearSegmentedColormap
from matplotlib.path import Path
import numpy as np
import shapely
from shapely.geometry.polygon import orient

from ._density_grid import DensityGrid, _CRS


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
    xy = None if longitude_column is None and latitude_column is None else (longitude_column, latitude_column)
    if isinstance(df0, DensityGrid):
        if level != "comune" or any(v is not None for v in (
                weights, color_column, method, cell_m, sigma_m, territory, bw_method, xy, geometry_column, input_crs)):
            raise ValueError("Set calculation options when building DensityGrid.")
        grid = df0
    else:
        grid = DensityGrid(df0, weights=color_column if weights is None else weights,
                           territory=territory, level=level, method=method, cell_m=cell_m,
                           sigma_m=sigma_m, xy=xy, crs=input_crs, geometry_column=geometry_column,
                           bw_method=bw_method)
    land, method, weights = grid.land, grid.method, grid.weights
    xe, ye, values = grid.x_edges, grid.y_edges, grid.values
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
