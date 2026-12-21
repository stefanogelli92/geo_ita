"""Standalone Bokeh maps. Only explicitly rendered data are embedded."""
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from bokeh.embed import file_html
from bokeh.io import show
from bokeh.layouts import column, row
from bokeh.models import (CategoricalColorMapper, ColorBar, ColumnDataSource, CustomJS,
                          DataTable, HoverTool, LabelSet, Legend, LegendItem, LinearColorMapper, Select, TableColumn)
from bokeh.plotting import figure
from bokeh.resources import INLINE
from matplotlib import colormaps
from matplotlib.colors import to_hex

from . import config as cfg
from ._map_background import add_background
from ._map_layers import label_texts, point_sizes


def _canvas(bounds, title, size, crs=3857):
    l, b, r, t = bounds
    w, h = size
    w, h = max(100, w-12), max(100, h-117)
    scale = max((r-l)/w, (t-b)/h) * .54
    x, y = (l+r)/2, (b+t)/2
    p = figure(name="geo_ita_map", tags=[crs], title=title or "", frame_width=w, frame_height=h,
               x_range=(x-w*scale, x+w*scale), y_range=(y-h*scale, y+h*scale),
               tools="pan,wheel_zoom,box_zoom,reset,save,tap", active_scroll="wheel_zoom",
               match_aspect=True, toolbar_location="above", background_fill_color="#f5f8fa")
    p.axis.visible = p.grid.visible = False
    p.toolbar.logo = None
    p.outline_line_color = None
    p.title.text_color = "#17394b"
    return p


def _finish(view, save_path, show_plot):
    if save_path:
        Path(save_path).write_text(file_html(view, INLINE, "geo_ita"), encoding="utf-8")
    if show_plot:
        show(view, resources=INLINE)
    return view


def _table(source, fields):
    return DataTable(source=source, columns=[TableColumn(field=k, title=v) for k,v in fields.items()],
                     index_position=None, width=max(330, 125*len(fields)),
                     height=min(420, 42+28*len(source.data["x"])), row_height=28)


def _mapper(values, cmap, low=None, high=None):
    if pd.api.types.is_numeric_dtype(values):
        a = values.to_numpy(dtype=float, na_value=np.nan)
        valid = a[np.isfinite(a)]
        if low is None:
            low = float(valid.min()) if valid.size else 0
        if high is None:
            high = float(valid.max()) if valid.size else low+1
            if high == low:
                high += 1
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("Invalid scale limits.")
        palette = [to_hex(c) for c in colormaps[cmap](np.linspace(0, 1, 256))]
        return a, LinearColorMapper(low=low, high=high, palette=palette, nan_color="#dce4e7")
    a = values.astype(str).tolist()
    factors = sorted(set(a))
    return a, CategoricalColorMapper(factors=factors, palette=[
        to_hex(colormaps["tab20"](i % 20)) for i in range(len(factors))])


def _polygons(geometry):
    # Preserve islands and interior rings in the Bokeh multi_polygon format.
    parts = [[np.asarray(r.coords)[:, :2] for r in (p.exterior, *p.interiors)]
             for p in shapely.get_parts(geometry) if p.geom_type == "Polygon" and not p.is_empty]
    return tuple([[ring[:, i].tolist() for ring in part] for part in parts] for i in (0, 1))


def areas(frame, name, indicators, shapes, title=None, title_size="18px", fig_size=(650, 670),
          save_path=None, show_plot=True, *, table=True, labels=False, cmap="YlGnBu",
          vmin=None, vmax=None, add_map_background=False):
    if frame.empty or not indicators:
        raise ValueError("Select at least one area and indicator.")
    if len(set(indicators.values())) != len(indicators):
        raise ValueError("Use distinct indicator titles.")
    df = (frame if frame.crs else frame.set_crs(cfg.SHAPE_CRS)).to_crs(3857)
    p = _canvas(df.total_bounds, title, fig_size)
    p.title.text_font_size = title_size
    if add_map_background:
        add_background(p, df, True)
    tolerance = min(300, np.ptp(df.total_bounds[::2])/fig_size[0]*.35)
    geom = df.geometry.simplify(tolerance)
    xs, ys = zip(*map(_polygons, geom))
    centers = geom.representative_point()
    source = ColumnDataSource(dict(xs=list(xs), ys=list(ys), area=df[name].tolist(),
                                   x=centers.x.tolist(), y=centers.y.tolist()))
    fields = {"area": "Area"}
    groups = []
    for i, (key, caption) in enumerate(indicators.items()):
        field = f"indicator_{i}"
        fields[field] = caption
        values, mapper = _mapper(df[key], cmap, vmin, vmax)
        source.add(values, field)
        numeric = isinstance(mapper, LinearColorMapper)
        renderer = p.multi_polygons(xs="xs", ys="ys", source=source, name=field, visible=i==0,
                                    fill_color=dict(field=field, transform=mapper),
                                    line_color="white", line_width=1, hover_line_color="#294455",
                                    nonselection_fill_alpha=.4)
        group = [renderer]
        if numeric:
            bar = ColorBar(color_mapper=mapper, title=caption, visible=i==0, height=10,
                           orientation="horizontal", title_text_font_style="normal")
            p.add_layout(bar, "below")
            group.append(bar)
        else:
            legend = Legend(items=[LegendItem(label={"field":field}, renderers=[renderer])],
                            visible=i==0, orientation="horizontal")
            p.add_layout(legend, "below")
            group.append(legend)
        if labels:
            source.add(label_texts(df, labels, key), "text_"+field)
            label = LabelSet(source=source, x="x", y="y", text="text_"+field, visible=i==0,
                             text_align="center", text_font_size="11px", background_fill_color="white",
                             background_fill_alpha=.85)
            p.add_layout(label)
            group.append(label)
        groups.append(group)
        p.add_tools(HoverTool(renderers=[renderer], attachment="below", tooltips=[("Area","@area"),(caption,"@"+field)]))
    for shape, width, _ in shapes:
        shape = (shape if shape.crs else shape.set_crs(cfg.SHAPE_CRS)).to_crs(3857)
        lines = [g.exterior.coords.xy for g in shapely.get_parts(shape.geometry.simplify(tolerance).array)
                 if g.geom_type == "Polygon" and not g.is_empty]
        if lines:
            p.multi_line([list(x) for x,y in lines], [list(y) for x,y in lines],
                         line_color="#355368", line_width=width)
    controls = []
    if len(groups)>1:
        selector = Select(name="indicator", title="Indicator", value="0",
                          options=[(str(i),v) for i,v in enumerate(indicators.values())])
        selector.js_on_change("value", CustomJS(args=dict(groups=groups), code="""
            groups.forEach((items,i) => items.forEach(item => item.visible = i === Number(cb_obj.value)))
        """))
        controls.append(selector)
    if table:
        controls.append(_table(source, fields))
    return _finish(row(p, column(*controls)) if controls else p, save_path, show_plot)


def points(df, shape, filtered, color_column, info_dict, title, table, width, height,
           save_path, show_plot, online, ax, size_column, labels, color, marker_size, layer_name):
    if ax is None:
        p = _canvas(shape.total_bounds, title, (width,height))
        add_background(p, shape, online)
        ax = p
    else:
        p = ax.select_one({"name":"geo_ita_map"})
        if p is None:
            raise ValueError("Expected an interactive geo_ita map.")
        if title:
            p.title.text = title
    if filtered:
        df = df.to_crs(shape.crs)
        df = df.loc[df.geometry.intersects(shapely.union_all(shape.geometry.array))]
    if df.empty:
        raise ValueError("No sites inside the selected territory.")
    data = df.to_crs(p.tags[0])
    sizes, ticks = point_sizes(data, size_column, marker_size)
    source = ColumnDataSource(dict(x=data.geometry.x.tolist(), y=data.geometry.y.tolist(),
                                   diameter=np.sqrt(sizes) if ticks else sizes))
    fields = {}
    if info_dict is None:
        info_dict = {k:str(k) for k in df.columns[:10] if k != df.geometry.name}
    for i,(key,caption) in enumerate(info_dict.items()):
        field = f"info_{i}"
        source.add(df[key].tolist(), field)
        fields[field] = caption
    if color_column:
        values, mapper = _mapper(df[color_column], "viridis")
        source.add(values, "point_color")
        color = dict(field="point_color", transform=mapper)
        if isinstance(mapper, LinearColorMapper):
            p.add_layout(ColorBar(color_mapper=mapper, title=color_column), "right")
    circles = p.scatter(x="x", y="y", source=source, size="diameter", fill_color=color,
                        line_color="white", line_width=1.4, name="sites")
    # Keep the toggle independent of any categorical area legend.
    toggle = Legend(items=[LegendItem(label=layer_name, renderers=[circles])],
                    location="top_right", click_policy="hide", padding=5, margin=5)
    p.add_layout(toggle)
    if fields:
        p.add_tools(HoverTool(renderers=[circles], attachment="above", point_policy="follow_mouse", tooltips=[(v,"@"+k) for k,v in fields.items()]))
    if labels:
        source.add(label_texts(data, labels, size_column or color_column), "text")
        label = LabelSet(source=source, x="x", y="y", text="text", x_offset=9, y_offset=7,
                         text_font_size="12px", background_fill_color="white")
        p.add_layout(label)
        circles.js_link("visible", label, "visible")
    if table and fields:
        ax = row(ax, _table(source, fields))
    return _finish(ax, save_path, show_plot)


def plot_density_map_interactive(grid, *, title=None, fig_size=(660, 600), cmap="YlGnBu",
                                 legend_label=None, save_path=None, show_plot=True):
    """Explore a DensityGrid. Hover reports the value at the cell centre."""
    from ._density_grid import DensityGrid
    if not isinstance(grid, DensityGrid):
        raise TypeError("Pass a DensityGrid.")
    x, y = grid.x_edges, grid.y_edges
    p = _canvas((x[0],y[0],x[-1],y[-1]), title, fig_size, 3035)
    z = grid.values.copy()
    land = grid.land
    shapely.prepare(land)
    z[~shapely.intersects_xy(land, (x[:-1]+x[1:])/2, ((y[:-1]+y[1:])/2)[:,None])] = np.nan
    _, mapper = _mapper(pd.Series(z.ravel()), cmap, 0)
    mapper.nan_color = "#00000000"
    image = p.image(image=[z], x=x[0], y=y[0], dw=x[-1]-x[0], dh=y[-1]-y[0], color_mapper=mapper)
    units = "km²" if grid.method=="smooth" else f"{grid.cell_m:g} m cell"
    label = legend_label or f"{grid.weights or 'Points'} / {units}"
    p.add_layout(ColorBar(color_mapper=mapper, title=label, orientation="horizontal"), "below")
    p.add_tools(HoverTool(renderers=[image], attachment="below", tooltips=[("Cell · " + label,"@image{0,0.00}")]))
    xs, ys = _polygons(land.simplify(grid.cell_m/20))
    p.multi_polygons(xs=[xs],ys=[ys],line_color="#4b6670",fill_alpha=0)
    return _finish(p, save_path, show_plot)
