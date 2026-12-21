import logging
from typing import Union, Dict, List, Optional
from pathlib import Path

from importlib import import_module
import matplotlib.pyplot as plt
from matplotlib.pyplot import get_cmap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.axes import Axes
import numpy as np
import pandas as pd
import geopandas as gpd
from pandas.api.types import is_numeric_dtype, is_string_dtype
from valdec.decorators import validate
from geo_ita.src import _interactive
from geo_ita.src._density_map import plot_density_map

import geo_ita.src.config as cfg
from geo_ita.src._map_layers import annotate, classified, label_texts, point_sizes
from geo_ita.src._data import get_df
from geo_ita.src._data_enrichment import (
    _clean_denomination_text, AddGeographicalInfo, _get_margins
)
from geo_ita.src.utils import infer_geographical_category, get_tag_registry, ensure_list, GeoLevel, CodeLevel, \
    clean_denomination_text_value, _linear_colormap, _human_format

logger = logging.getLogger('_plot')
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

PLOT_SUFFIX_COLUMNS = "_plot_suffix_addGeoInfo"
PLOT_VALUE_COLUMN = "geo_ita_value_plot"


@validate
def plot_choropleth_map_regionale(
    df: pd.DataFrame,
    regione_column: str,
    color_column: str,
    **kwargs,
) -> Optional[Axes]:
    """
    Wrapper for regioni choropleth map plotting.

    Args:
        df (pd.DataFrame): DataFrame containing the data to plot.
        regione_column (str): Column name in `df` with regione identifiers.
        color_column (str): Column name in `df` with values to visualize.
        kwargs: Additional arguments passed to the generic `plot_choropleth_map`.

    Returns:
        Matplotlib axes for additional layers.
    """
    return _create_choropleth_map(df, regione_column, color_column, GeoLevel.REGIONE, interactive=False, **kwargs)


@validate
def plot_choropleth_map_provinciale(
    df: pd.DataFrame,
    provincia_column: str,
    color_column: str,
    **kwargs,
) -> Optional[Axes]:
    """
    Wrapper for province choropleth map plotting.

    Args:
       df (pd.DataFrame): DataFrame containing the data to plot.
       provincia_column (str): Column name in `df` with provincia identifiers.
       color_column (str): Column name in `df` with values to visualize.
       kwargs: Additional arguments passed to the generic `plot_choropleth_map`.

    Returns:
       Matplotlib axes for additional layers.
    """
    return _create_choropleth_map(df, provincia_column, color_column, GeoLevel.PROVINCIA, interactive=False, **kwargs)


@validate
def plot_choropleth_map_comunale(
    df: pd.DataFrame,
    comune_column: str,
    color_column: str,
    **kwargs
) -> Optional[Axes]:
    """
    Wrapper for comuni choropleth map plotting.

    Args:
      df (pd.DataFrame): DataFrame containing the data to plot.
      comune_column (str): Column name in `df` with comune identifiers.
      color_column (str): Column name in `df` with values to visualize.
      kwargs: Additional arguments passed to the generic `plot_choropleth_map`.

    Returns:
      Matplotlib axes for additional layers.
    """
    return _create_choropleth_map(df, comune_column, color_column, GeoLevel.COMUNE, interactive=False, **kwargs)


@validate("return", exclude=True)
def plot_choropleth_map_comunale_interactive(
    df: pd.DataFrame,
    comune_column: str,
    color_columns: Union[str, list, dict],
    **kwargs
):
    """
    Wrapper for comuni choropleth map plotting.

    Args:
      df (pd.DataFrame): DataFrame containing the data to plot.
      comune_column (str): Column name in `df` with comune identifiers.
      color_columns (Union[str, list, dict]): Columns name in `df` with values to visualize.
      kwargs: Additional arguments passed to the generic `plot_choropleth_map`.

    Returns:
      Bokeh view for display or point overlays.
    """
    return _create_choropleth_map(df, comune_column, color_columns, GeoLevel.COMUNE, interactive=True, **kwargs)


@validate("return", exclude=True)
def plot_choropleth_map_provinciale_interactive(
    df: pd.DataFrame,
    provincia_column: str,
    color_columns: Union[str, list, dict],
    **kwargs
):
    """
    Wrapper for province choropleth map plotting.

    Args:
      df (pd.DataFrame): DataFrame containing the data to plot.
      provincia_column (str): Column name in `df` with provincia identifiers.
      color_columns (Union[str, list, dict]): Columns name in `df` with values to visualize.
      kwargs: Additional arguments passed to the generic `plot_choropleth_map`.

    Returns:
      Bokeh view for display or point overlays.
    """
    return _create_choropleth_map(df, provincia_column, color_columns, GeoLevel.PROVINCIA, interactive=True, **kwargs)


@validate("return", exclude=True)
def plot_choropleth_map_regionale_interactive(
    df: pd.DataFrame,
    regione_column: str,
    color_columns: Union[str, list, dict],
    **kwargs
):
    """
    Wrapper for regioni choropleth map plotting.

    Args:
      df (pd.DataFrame): DataFrame containing the data to plot.
      regione_column (str): Column name in `df` with regione identifiers.
      color_columns (Union[str, list, dict]): Columns name in `df` with values to visualize.
      kwargs: Additional arguments passed to the generic `plot_choropleth_map`.

    Returns:
      Bokeh view for display or point overlays.
    """
    return _create_choropleth_map(df, regione_column, color_columns, GeoLevel.REGIONE, interactive=True, **kwargs)


def _create_choropleth_map(
    df0: pd.DataFrame,
    geo_column: str,
    color_columns: Union[str, list, dict],
    geo_level: GeoLevel,
    filter_regione: Optional[Union[str, List[str]]] = None,
    filter_provincia: Optional[Union[str, List[str]]] = None,
    filter_comune: Optional[Union[str, List[str]]] = None,
    fillna: Optional[Union[float, str, bool]] = 0,
    interactive: bool = False,
    aggregate_function: Optional[Union[str, list]] = None,
    **kwargs
):
    """
    Plots a choropleth map at the specified geographic level.

    Args:
       df0 (pd.DataFrame): DataFrame containing the data to plot.
       geo_column (str): Column name in `df` that contains the geographic identifiers.
       color_columns (Union[str, list, dict]): Column names in `df` that contains the values to be visualized.
       geo_level (GeoLevel): Geographic level to plot (e.g., REGIONE, PROVINCIA, COMUNE).
       filter_regione (Union[str, List[str]], optional): Filter for specific regions. Defaults to None.
       filter_provincia (Union[str, List[str]], optional): Filter for specific provinces. Defaults to None.
       filter_comune (Union[str, List[str]], optional): Filter for specific municipalities. Defaults to None.
       fillna (Union[float, str, bool], optional): Value to fill NaN values. Defaults to 0.
       interactive (bool, optional): Whether to create an interactive plot. Defaults to False.
       kwargs: Additional arguments passed to the generic `_plot_choropleth_map`.

    Returns:
       None
    """
    # Todo add unità di misura labels / clorobar
    # Todo Cambio nome legenda
    # Todo Plot backgroud regions grey
    # Todo auto check if center scale and use 3 color map

    df = _prepare_choropleth_data(df0, geo_column, geo_level)
    geo_column = get_tag_registry(CodeLevel.CODE, geo_level)

    shape = get_df(geo_level)

    filter_level, filter_list = _get_filter_params(filter_regione, filter_provincia, filter_comune)
    filter_list = ensure_list(filter_list)
    shape = _filter_data(shape, filter_list, filter_level)

    color_columns = color_columns if isinstance(color_columns, dict) else {v: v for v in ensure_list(color_columns)}

    col_list = list(color_columns.keys())
    col_list.append(geo_column)

    # Aggregate observations first so geometry and parent boundaries survive.
    # Preserve user fields used by templates and priority on one-row-per-area inputs.
    extra = []
    if not interactive or kwargs.get("labels"):
        from string import Formatter
        spec = kwargs.get("labels")
        if isinstance(spec, str):
            extra = ([name for _, name, _, _ in Formatter().parse(spec) if name]
                     if "{" in spec else [spec])
        elif isinstance(spec, list):
            extra = list(spec)
        if kwargs.get("label_priority") is not None:
            extra.append(kwargs["label_priority"])
        extra = [c for c in dict.fromkeys(extra) if c in df and c not in col_list and c not in shape]
    df = df[col_list + extra]
    if df[geo_column].duplicated().any():
        if aggregate_function is None:
            raise ValueError("Multiple observations per area. Set aggregate_function or group first.")
        if extra:
            raise ValueError("Aggregate additional label and priority columns before mapping repeated areas.")
        functions = aggregate_function if isinstance(aggregate_function, list) else [aggregate_function] * len(color_columns)
        if len(functions) != len(color_columns):
            raise ValueError("Provide one aggregation per colour column.")
        df = df.groupby(geo_column, as_index=False).agg(dict(zip(color_columns, functions)))

    df = shape.merge(df, how="left", on=geo_column, suffixes=["_new", ""])
    for col in color_columns:
        if fillna is not None or not is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(fillna if is_numeric_dtype(df[col]) else "NaN")

    df = gpd.GeoDataFrame(df, geometry="geometry")

    shape_list = get_boundaries_list(geo_level, df)

    line_width = 0.2 if geo_level in [GeoLevel.COMUNE, None] else 0.4 if geo_level == GeoLevel.PROVINCIA else 0.8

    if not interactive:
        return _plot_choropleth_map(df, list(color_columns.keys())[0], shape_list, line_width, **kwargs)
    else:
        return _interactive.areas(df, get_tag_registry(CodeLevel.DENOMINATION, geo_level),
                                  color_columns, shape_list, **kwargs)


def _prepare_choropleth_data(df0, geo_column, geo_level):
    """
    Prepares the DataFrame for choropleth map plotting.
    """
    geo_inf = AddGeographicalInfo(df0)
    if geo_level == GeoLevel.COMUNE:
        geo_inf.set_comuni_tag(geo_column)
    elif geo_level == GeoLevel.PROVINCIA:
        geo_inf.set_province_tag(geo_column)
    elif geo_level == GeoLevel.REGIONE:
        geo_inf.set_regioni_tag(geo_column)
    geo_inf.run_simple_match()
    if geo_level == GeoLevel.COMUNE and geo_inf.detail_level[geo_level][1] == CodeLevel.DENOMINATION:
        geo_inf.run_find_frazioni()
        geo_inf.run_similarity_match(unique_flag=False)
        geo_inf.accept_similarity_result()
    df = geo_inf.get_result(handle_duplicate_column="overwrite", drop_not_match=True)
    if len(df) < len(df0):
        logger.warning("Map excludes %d of %d unmatched rows", len(df0) - len(df), len(df0))
    return df


def _filter_data(shape, filter_list, filter_level):
    """
    Filters the shape DataFrame based on user input.
    """
    if filter_list is not None:
        code_filter = infer_geographical_category(filter_list)
        tag_filter = get_tag_registry(code_filter, filter_level)
        if code_filter == CodeLevel.CODE:
            codes = pd.to_numeric(pd.Series(filter_list), errors="coerce").dropna()
            return shape[pd.to_numeric(shape[tag_filter], errors="coerce").isin(codes)]
        elif code_filter == CodeLevel.SIGLA:
            filter_list = [x.lower() for x in filter_list]
        else:
            filter_list = [clean_denomination_text_value(x) for x in filter_list]
        shape = shape[_clean_denomination_text(shape[tag_filter]).isin(filter_list)]
    return shape


def _get_filter_params(filter_regione, filter_provincia, filter_comune):
    """
    Determines the appropriate filter list and level based on user input.
    """
    if filter_regione:
        return GeoLevel.REGIONE, filter_regione
    elif filter_provincia:
        return GeoLevel.PROVINCIA, filter_provincia
    elif filter_comune:
        return GeoLevel.COMUNE, filter_comune
    return None, None


def get_boundaries_list(geo_level, df):
    """
    Returns a list of shapes to be plotted on the map.
    """
    shape_list = []
    if geo_level == GeoLevel.COMUNE:
        shape_province = get_df(GeoLevel.PROVINCIA)
        shape_province = shape_province[shape_province[cfg.TAG_PROVINCIA].isin(df[cfg.TAG_PROVINCIA].unique())]
        shape_province = gpd.GeoDataFrame(shape_province, geometry="geometry")
        shape_list.append((shape_province, 0.4, GeoLevel.PROVINCIA))
        shape_regioni = get_df(GeoLevel.REGIONE)
        shape_regioni = shape_regioni[shape_regioni[cfg.TAG_REGIONE].isin(df[cfg.TAG_REGIONE].unique())]
        shape_regioni = gpd.GeoDataFrame(shape_regioni, geometry="geometry")
        shape_list.append((shape_regioni, 0.8, GeoLevel.REGIONE))
    elif geo_level == GeoLevel.PROVINCIA:
        shape_regioni = get_df(GeoLevel.REGIONE)
        shape_regioni = shape_regioni[shape_regioni[cfg.TAG_REGIONE].isin(df[cfg.TAG_REGIONE].unique())]
        shape_regioni = gpd.GeoDataFrame(shape_regioni, geometry="geometry")
        shape_list.append((shape_regioni, 0.8, GeoLevel.REGIONE))
    return shape_list


def _plot_choropleth_map(
    df: gpd.GeoDataFrame,
    color_column: str,
    boundary_list: List,
    line_width,
    color_scale: str = "blue",
    ax: Axes = None,
    title: str = None,
    title_size: Union[int, float] = None,
    show_colorbar: bool = True,
    min_value: float = None,
    max_value: float = None,
    value_tag: str = "value",
    print_labels: bool = True,
    prefix: str = "",
    suffix: str = "",
    labels_size: Union[int, float] = None,
    label_format: callable = _human_format,
    facecolor: Union[str, bool] = True,
    fig_size: tuple = (20, 10),
    save_path: Union[str, Path] = None,
    show_plot: bool = True,
    dpi: int = 100,
    *, labels=None, label_layout="move", label_priority=None, label_box=False,
    label_size=None, cmap=None, breaks=None, vmin=None, vmax=None, legend_label=None,
):
    """
    Plots a choropleth map with the specified parameters.

    Args:
         df (gpd.GeoDataFrame): DataFrame containing the data to plot.
         color_column (str): Column name in `df` with the values to visualize.
         boundary_list (List): List of shapes to be plotted on the map.
         line_width: Width of the boundary lines.
         color_scale (str): Name of the color to use. Defaults to "blue".
         ax (Axes): Matplotlib Axes object to plot on. Defaults to None.
         title (str): Title of the plot. Defaults to None.
         title_size (Union[int, float]): Font size for the title. Defaults to None.
         show_colorbar (bool): Whether to display the colorbar. Defaults to True.
         min_value (float): Minimum value for the colorbar. Defaults to None.
         max_value (float): Maximum value for the colorbar. Defaults to None.
         value_tag (str): Column name in `df` with the values to visualize. Defaults to "value".
         print_labels (bool): Whether to print the labels. Defaults to True.
         prefix (str): Prefix to add to the values. Defaults to "".
         suffix (str): Suffix to add to the values. Defaults to "".
         labels_size (Union[int, float]): Font size for the labels. Defaults to None.
         facecolor (Union[str, bool]): Background color of the plot. Defaults to True.
         fig_size (tuple): Size of the figure. Defaults to (20, 10).
         save_path (Union[str, Path]): Path to save the plot. Defaults to None.
         show_plot (bool): Whether to display the plot. Defaults to True.
         dpi (int): Resolution of the saved plot. Defaults to 100.
    """
    facecolor = "azure" if facecolor is True else "white" if facecolor is False else facecolor

    label_format_tot = lambda x: str(prefix) + label_format(x) + str(suffix)

    fig = None
    if ax is None:
        fig, ax = plt.subplots(1, figsize=fig_size, facecolor=facecolor)
        if title:
            if (title_size is None) and (labels_size is None):
                title_size = 'large'
            elif (title_size is None) and (labels_size is not None):
                title_size = labels_size * 1.1
            ax.set_title(title, fontsize=title_size)
    ax.axis('off')

    ax._geo_ita_crs = df.crs or cfg.SHAPE_CRS
    size = label_size or labels_size or 11
    if is_numeric_dtype(df[color_column]):
        df = df.copy()
        df[color_column] = df[color_column].astype(float).replace([np.inf, -np.inf], np.nan)
        if df[color_column].isna().all():
            raise ValueError("No finite values for the selected areas.")
        texts = None
        if labels is None and print_labels:
            # Preserve the original implicit positive-only, formatted labels.
            texts = [label_format_tot(v) if v > 0 else "" for v in df[color_column]]
        _draw_numeric(ax, df, color_column, cmap or _linear_colormap(color_name2=color_scale),
                      breaks, min_value if vmin is None else vmin,
                      max_value if vmax is None else vmax, legend_label,
                      labels, label_box, size, label_layout, label_priority, width=line_width,
                      show_colorbar=show_colorbar, formatter=label_format_tot, texts=texts)
    else:
        categories = list(pd.unique(df[color_column]))
        palette = get_cmap(cmap or ("tab10" if len(categories) <= 10 else "tab20"))
        colors = {key: palette(i % palette.N) for i, key in enumerate(categories)}
        df.plot(linewidth=line_width, edgecolor="0.8", ax=ax,
                color=[colors[v] for v in df[color_column]])
        ax.legend(title=legend_label or value_tag, handles=[
            Patch(facecolor=color, label=key) for key, color in colors.items()],
            bbox_to_anchor=(1.02, 1), loc="upper left")
        texts = label_texts(df, print_labels if labels is None else labels, color_column)
        annotate(ax, df, texts, label_box, size, values=pd.Categorical(df[color_column], categories=categories).codes % palette.N,
                 artist=plt.cm.ScalarMappable(norm=plt.Normalize(0, max(1,palette.N-1)), cmap=palette),
                 layout=label_layout, priority=label_priority)

    edgecolor = "0.6"
    for shape, lw, _ in boundary_list:
        shape.plot(facecolor="none", linewidth=lw, edgecolor=edgecolor, ax=ax)
        edgecolor = "0.4"

    if save_path is not None:
        ax.figure.savefig(save_path, bbox_inches="tight", dpi=dpi)
    if fig is not None and show_plot:
        plt.show()
    return ax


def _optional_plot_module(name, extra):
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name.split(".")[0]:
            raise
        raise ImportError(f"Install the geo-ita[{extra}] extra to use {name}.") from exc


def _map_points(frame, lat, lon, geometry, crs):
    """Use the spatial coordinate parser, preserving row order and duplicate sites."""
    from ._distances import coordinates
    if lat is None and lon is None and geometry is None and "geometry" not in frame and not isinstance(frame, gpd.GeoDataFrame):
        from ._data_enrichment import __find_coord_columns
        found, lat, lon = __find_coord_columns(frame)
        if not found:
            raise ValueError("Provide longitude and latitude columns or geometry.")
    if isinstance(frame, gpd.GeoDataFrame) and geometry is None and crs is None:
        # As in previous releases, the active geometry takes precedence.
        geometry = frame.geometry.name
    xy, pos, inverse = coordinates(frame, lat, lon, geometry, crs)
    if not len(pos):
        raise ValueError("No valid point coordinates.")
    data = frame.iloc[pos].copy()
    return gpd.GeoDataFrame(pd.DataFrame(data), geometry=gpd.points_from_xy(*xy[inverse].T, crs=4326))


@validate
def plot_point_map(
    df0: pd.DataFrame,
    latitude_column: Optional[str] = None,
    longitude_column: Optional[str] = None,
    geometry_column: Optional[str] = None,
    filter_comune: Union[str, List[str]] = None,
    filter_provincia: Union[str, List[str]] = None,
    filter_regione: Union[str, List[str]] = None,
    color_column: Optional[str] = None,
    color: Optional[str] = None,
    ax=None,
    title: Optional[str] = None,
    title_size: float = 20,
    legend_font: Union[int, float] = None,
    show_colorbar: bool = True,
    marker: str = "o",
    marker_size: int = 6,
    marker_alpha: float = 1,
    save_path: Union[str, Path] = None,
    add_map_background: bool = False,
    show_plot: bool = True,
    dpi: int = 100,
    *,
    size_column: Optional[str] = None,
    labels=False,
    label_box: bool = False,
    label_size: Union[int, float] = 11,
    label_layout: str = "move",
    label_priority: Optional[str] = None,
    overlay: bool = False, input_crs=None
) -> Axes:
    """
    Plot points, optionally on axes returned by plot_map.

    size_column scales marker area proportionally. labels accepts a column,
    a list or a format template. label_box adds a white background.
    label_layout defaults to move. label_priority names a numeric column.
    overlay keeps the existing extent and reprojects points to the map CRS.

    Args:
        df0 (pd.DataFrame): DataFrame containing the data to plot.
        latitude_column (str, optional): Column name for latitude. Defaults to None.
        longitude_column (str, optional): Column name for longitude. Defaults to None.
        geometry_column (str, optional): Column name for geographic data. Defaults to None.
        filter_comune (Union[str, List[str]], optional): Filter for specific Comune. Defaults to None.
        filter_provincia (Union[str, List[str]], optional): Filter for specific Provincia. Defaults to None.
        filter_regione (Union[str, List[str]], optional): Filter for specific Regione. Defaults to None.
        color_column (str, optional): Column name for color coding. Defaults to None.
        color (str, optional): Color to use for the points. Defaults to None.
        ax (Axes, optional): Matplotlib Axes object to plot on. Defaults to None.
        title (str, optional): Title of the plot. Defaults to None.
        title_size (float, optional): Font size for the title. Defaults to 20.
        legend_font (Union[int, float], optional): Font size for the legend. Defaults to None.
        show_colorbar (bool, optional): Whether to display the colorbar. Defaults to True.
        marker (str, optional): Marker style. Defaults to "o".
        marker_size (int, optional): Size of the points. Defaults to 6.
        marker_alpha (float, optional): Transparency of the points. Defaults to 0.7.
        save_path (Union[str, Path], optional): Path to save the plot. Defaults to None.
        add_map_background (bool, optional): Fetch online map tiles. Defaults to False.
        show_plot (bool, optional): Whether to display the plot. Defaults to True.
        dpi (int, optional): Resolution of the saved plot. Defaults to 100.

    Returns:
        Axes: Matplotlib Axes object with the plot.
    """
    if overlay and (ax is None or not getattr(ax, "_geo_ita_crs", None)):
        raise ValueError("overlay requires existing map axes with a known CRS.")
    if overlay and add_map_background:
        raise ValueError("Add the background on the base map before overlaying points.")
    df = _map_points(df0, latitude_column, longitude_column, geometry_column, input_crs)
    target = ax._geo_ita_crs if overlay else cfg.OPENSTREETMAP_CRS
    df = df.to_crs(target)
    if overlay:
        limits = ax.get_xlim(), ax.get_ylim()
        old_aspect = ax.get_aspect()


    filter_level, filter_list = _get_filter_params(filter_regione, filter_provincia, filter_comune)
    filter_list = ensure_list(filter_list)
    if filter_list is not None:
        shape = get_df(filter_level)
        shape = _filter_data(shape, filter_list, filter_level)
        shape = gpd.GeoDataFrame(shape, geometry="geometry")
        shape = shape.set_crs(cfg.SHAPE_CRS) if shape.crs is None else shape
        shape = shape.to_crs(target)
        df = gpd.tools.sjoin(df, shape[["geometry"]], predicate='within')
        shape_list = [(shape, 0.4, "0.6")]
        if overlay:
            shape_list = []
        elif filter_level == GeoLevel.REGIONE:
            shape_list.extend(_get_additional_shapes(GeoLevel.PROVINCIA, filter_list, filter_level))
        elif filter_level == GeoLevel.PROVINCIA:
            shape_list.extend(_get_additional_shapes(GeoLevel.COMUNE, filter_list, filter_level))
    else:
        shape_list = [] if overlay else _get_default_shapes()

    if ax is None:
        _, ax = plt.subplots()

    if title:
        ax.set_title(title, fontsize=title_size)

    sizes, ticks = point_sizes(df, size_column, marker_size)
    texts = label_texts(df, labels, size_column or color_column)
    old_legend = ax.get_legend()
    if old_legend is not None and (ticks or (color_column and not is_numeric_dtype(df[color_column]))):
        ax.add_artist(old_legend)
    start = len(ax.collections)
    _plot_points(df, ax, color_column, color, marker, sizes if ticks else marker_size,
                 marker_alpha, show_colorbar, legend_font)
    if overlay or ticks:
        for collection in list(ax.collections)[start:]:
            collection.set_zorder(6)
            if not color_column:
                collection.set_alpha(marker_alpha)
                collection.set_edgecolor("white")
    if ticks:
        if color_column and ax.get_legend() is not None and ax.get_legend() is not old_legend:
            ax.add_artist(ax.get_legend())
        handles = [plt.Line2D([], [], linestyle="", marker=marker, markersize=np.sqrt(area),
                              color=(color or "C0") if not color_column else "0.4", label=f"{v:g}")
                   for v, area in ticks]
        ax.legend(handles=handles, title=size_column, loc="upper left" if old_legend else "lower left",
                  frameon=False, labelspacing=1.5)
    annotate(ax, df, texts, label_box, label_size, sizes=sizes,
             layout=label_layout, priority=label_priority)
    if overlay:
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.set_aspect(old_aspect)
    if add_map_background:
        ctx = _optional_plot_module("contextily", "basemap")
        ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik)
    _plot_shapes(ax, shape_list)

    ax.axis('off')
    if save_path:
        ax.figure.savefig(save_path, bbox_inches='tight', dpi=dpi)
    if show_plot:
        plt.show()

    return ax


def _get_additional_shapes(level, filter_list, filter_level):
    shape = get_df(level)
    shape = _filter_data(shape, filter_list, filter_level)
    shape = gpd.GeoDataFrame(shape, geometry="geometry")
    shape = shape.set_crs(cfg.SHAPE_CRS)
    shape.to_crs(cfg.OPENSTREETMAP_CRS, inplace=True)
    return [(shape, 0.2, "0.8")]


def _get_default_shapes():
    shapes = []
    for level, lw, ec in [(GeoLevel.REGIONE, 0.4, "0.6"), (GeoLevel.PROVINCIA, 0.2, "0.8")]:
        shape = get_df(level)
        shape = gpd.GeoDataFrame(shape, geometry="geometry")
        if shape.crs is None:
            shape = shape.set_crs(cfg.SHAPE_CRS)
        shape.to_crs(cfg.OPENSTREETMAP_CRS, inplace=True)
        shapes.append((shape, lw, ec))
    return shapes


def _plot_points(df, ax, color_tag, color, marker, size, marker_alpha, show_colorbar, legend_font):
    if color_tag:
        if is_numeric_dtype(df[color_tag]):
            _plot_numeric_points(df, ax, color_tag, color, marker, size, marker_alpha, show_colorbar, legend_font)
        elif is_string_dtype(df[color_tag]):
            _plot_categorical_points(df, ax, color_tag, color, marker, size, marker_alpha, legend_font)
    else:
        ax.scatter(df.geometry.x, df.geometry.y, c=color, alpha=0.5, s=size)


def _plot_numeric_points(df, ax, color_tag, color, marker, size, marker_alpha, show_colorbar, legend_font):
    vmin, vmax = df[color_tag].min(), df[color_tag].max()
    cmap = get_cmap(color or "Blues")
    scatter = ax.scatter(df.geometry.x, df.geometry.y, c=df[color_tag], cmap=cmap, vmin=vmin, vmax=vmax,
                         alpha=marker_alpha,
                         linewidths=0.1, marker=marker, s=size, edgecolors="none")
    if show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm._A = []
        cbar = ax.figure.colorbar(sm, ax=ax)
        cbar.ax.tick_params(labelsize=legend_font or 12)


def _plot_categorical_points(df, ax, color_tag, color, marker, size, marker_alpha, legend_font):
    color_labels = df[color_tag].unique()
    n_color = len(color_labels)
    color = color or ("tab10" if n_color <= 10 else "tab20")
    cmap = get_cmap(color)
    rgb_values = [cmap(i) for i in range(n_color)]
    color_map = dict(zip(color_labels, rgb_values))

    for label in color_labels:
        df_plot = df[df[color_tag] == label]
        ax.scatter(df_plot.geometry.x, df_plot.geometry.y, color=color_map[label], label=label, alpha=marker_alpha,
                   linewidths=0.5, s=size if np.isscalar(size) else size[(df[color_tag] == label).to_numpy()],
                   marker=marker)

    ax.legend(loc="center left", title=color_tag, prop={'size': legend_font or 12},
              title_fontsize=(legend_font or 12) * 1.1, bbox_to_anchor=(1, 0.5))


def _plot_shapes(ax, shape_list):
    for shape, lw, ec in shape_list:
        shape.plot(facecolor="none", linewidth=lw, edgecolor=ec, ax=ax)


@validate("return", exclude=True)
def plot_point_map_interactive(
    df0: pd.DataFrame,
    latitude_column: str = None,
    longitude_column: str = None,
    geometry_column: str = None,
    filter_comune: Union[str, List[str]] = None,
    filter_provincia: Union[str, List[str]] = None,
    filter_regione: Union[str, List[str]] = None,
    color_column: str = None,
    info_dict: Dict[str, str] = None,
    title: str = None,
    table: Optional[bool] = None,
    width: int = 1500,
    height: int = 800,
    save_path: Union[str, Path] = None,
    show_plot: bool = True,
    add_map_background: bool = False,
    *, ax=None, overlay: bool = False, size_column=None, labels=False,
    color="#df5b29", marker_size=9, layer_name="Sites", input_crs=None,
):
    """Return a standalone Bokeh view or add sites to an interactive map.

    Supply info_dict={column: caption} to limit exported tooltip and table fields.
    The site table defaults to on for standalone maps and off for overlays.
    """
    if overlay != (ax is not None):
        raise ValueError("Set overlay=True and ax to an existing interactive map together.")
    if overlay and add_map_background:
        raise ValueError("Choose the background on the base map.")
    df = _map_points(df0, latitude_column, longitude_column, geometry_column, input_crs)
    filtered = any(v is not None for v in (filter_comune, filter_provincia, filter_regione))
    shape = None
    if not overlay or filtered:
        _, shape = _get_margins(filter_comune=filter_comune, filter_provincia=filter_provincia,
                                filter_regione=filter_regione, crs=cfg.OPENSTREETMAP_CRS)
    return _interactive.points(df, shape, filtered, color_column, info_dict, title,
                               not overlay if table is None else table, width, height,
                               save_path, show_plot, add_map_background, ax, size_column,
                               labels, color, marker_size, layer_name)


def plot_map(areas, column, *, title=None, legend_label=None, cmap="YlGnBu",
             save_path=None, show_plot=True, ax=None, labels=False, label_box=False,
             breaks=None, vmin=None, vmax=None, crs=None, label_size=11,
             label_layout="move", label_priority=None):
    """Draw a numeric column from a registry or another polygon frame, offline.

    Use labels=True, a column, a list or a template such as "{name}\\n{rate:.1f}%".
    label_layout defaults to move. A larger label_priority value wins.
    label_box adds a white background. Use breaks for discrete bands or
    vmin and vmax for a continuous scale. crs declares untagged geometries.
    Returns the Matplotlib axes. Missing observations use grey, independently
    of the numeric scale. Provide one row per area and a geometry column.
    """
    if "geometry" not in areas or column not in areas:
        raise ValueError("Provide geometry and the requested numeric column.")
    data = gpd.GeoDataFrame(areas, geometry="geometry")
    if not is_numeric_dtype(data[column]):
        raise TypeError("Choose a numeric column.")
    data = data.loc[data.geometry.notna() & ~data.geometry.is_empty].copy()
    if data.empty or not data.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("Expected polygon areas with usable geometry.")
    data[column] = data[column].astype(float).replace([np.inf, -np.inf], np.nan)
    if data[column].isna().all():
        raise ValueError("The selected areas contain no finite values.")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 8), layout="constrained")
    if crs is not None:
        data = data.set_crs(crs)
    ax._geo_ita_crs = data.crs
    _draw_numeric(ax, data, column, cmap, breaks, vmin, vmax, legend_label,
                  labels, label_box, label_size, label_layout, label_priority)
    if title:
        ax.set_title(title, fontsize=16, color="#183449", weight="bold", pad=12)
    if save_path is not None:
        ax.figure.savefig(save_path, bbox_inches="tight", dpi=160)
    if show_plot:
        plt.show()
    return ax



def _draw_numeric(ax, data, column, cmap, breaks, vmin, vmax, legend_label,
                  labels, label_box, label_size, label_layout, label_priority,
                  *, width=.55, show_colorbar=True, formatter=None, texts=None):
    """Common scale, legend and annotation path for numeric polygon maps."""
    values = data[column]
    texts = label_texts(data, labels, column) if texts is None else texts
    handles = []
    title_key = legend_label or column.replace("_", " ").capitalize()
    if breaks is not None:
        if vmin is not None or vmax is not None:
            raise ValueError("Use breaks or vmin/vmax separately.")
        cmap, norm, handles = classified(values, breaks, cmap)
        options = dict(norm=norm, legend=False)
    else:
        low = values.min() if vmin is None else vmin
        high = values.max() if vmax is None else vmax
        if not np.isfinite([low, high]).all() or ((vmin is not None or vmax is not None) and low >= high):
            raise ValueError("Provide finite limits with vmin < vmax.")
        options = dict(vmin=vmin, vmax=vmax, legend=show_colorbar,
                       legend_kwds={"orientation": "horizontal", "shrink": .78, "pad": .025,
                                    "label": title_key})
    if not show_colorbar:
        options.pop("legend_kwds", None)
    if formatter and show_colorbar and breaks is None:
        options["legend_kwds"] = {"format": FuncFormatter(lambda x, pos: formatter(x)),
                                  "label": legend_label or ""}
    first = len(ax.collections)
    data.plot(column=column, ax=ax, cmap=cmap, linewidth=width, edgecolor="#748792",
              missing_kwds={"color": "#d9dce1"}, **options)
    annotate(ax, data, texts, label_box, label_size, values=values.to_numpy(), artist=ax.collections[first],
             layout=label_layout, priority=label_priority)
    ax.set_axis_off()
    if data[column].isna().any():
        handles.append(Patch(facecolor="#d9dce1", label="No data"))
    if not show_colorbar:
        return
    if breaks is not None:
        ax.legend(handles=handles, title=title_key, loc="upper center", bbox_to_anchor=(.5, 0),
                  ncol=min(4, len(handles)), frameon=False)
    elif handles:
        ax.legend(handles=handles, loc="lower left", frameon=False)


def plot_coverage(area, *, sites=None, longitude_column="lon", latitude_column="lat",
                  ax=None, title=None, show_plot=True, save_path=None, dpi=150,
                  colors=None, show_legend=True):
    """Draw the zones from coverage(mode="area", return_geometry=True)."""
    zones = getattr(area, "geometries", None)
    if zones is None:
        raise ValueError("Use coverage with mode='area' and return_geometry=True.")
    palette = {"uncovered": "#e0e8ed", "exclusive": "#73cdbc", "overlap": "#0d5f73"}
    if colors is not None:
        if not set(colors).issubset(palette):
            raise ValueError("Choose uncovered, exclusive or overlap colours.")
        palette.update(colors)
    if ax is None:
        _, ax = plt.subplots(figsize=(7,6), layout="constrained")
    ax._geo_ita_crs = zones.crs
    visible = zones[~zones.is_empty]
    visible.plot(ax=ax, color=visible.zone.map(palette), edgecolor="#748792", linewidth=.5)
    if sites is not None:
        plot_point_map(sites, ax=ax, overlay=True, longitude_column=longitude_column,
                       latitude_column=latitude_column, marker_size=65,
                       color="#132c46", show_plot=False)
    if show_legend:
        names = {"uncovered":"Outside", "exclusive":"One site", "overlap":"Multiple sites"}
        ax.legend(handles=[Patch(facecolor=v, label=names[k]) for k,v in palette.items()],
                  loc="upper center", bbox_to_anchor=(.5,0), frameon=False, ncol=3)
    if title:
        ax.set_title(title)
    ax.set_axis_off()
    if save_path:
        ax.figure.savefig(save_path, bbox_inches="tight", dpi=dpi)
    if show_plot:
        plt.show()
    return ax
