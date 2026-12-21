"""Shared helpers for Matplotlib maps."""
from string import Formatter
from geo_ita.src._label_layout import register

import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.pyplot import get_cmap
from shapely.ops import polylabel


def label_texts(data, labels, default):
    if labels is False or labels is None:
        return None
    if labels is True:
        if default is None:
            raise ValueError("Specify a label column for points without a size or color column.")
        labels = default
    if isinstance(labels, str) and labels not in data and "{" in labels:
        fields = [key for _, key, _, _ in Formatter().parse(labels) if key is not None]
        if any(key not in data or any(c in key for c in ".[]") for key in fields):
            raise ValueError("Use simple column names in the label template.")
        return [labels.format_map(row) if all(pd.notna(row[k]) for k in fields) else ""
                for row in data[list(dict.fromkeys(fields))].to_dict("records")]
    cols = [labels] if isinstance(labels, str) else labels
    if not isinstance(cols, list) or not cols or any(c not in data for c in cols):
        raise ValueError("labels must be a column, a list of columns or a format template.")
    return ["\n".join(f"{v:g}" if isinstance(v, float) and v.is_integer() else str(v)
                      for v in values if pd.notna(v))
            for values in data[cols].itertuples(index=False, name=None)]


def annotate(ax, data, texts, boxed, font_size, *, values=None, sizes=None, artist=None,
             layout="move", priority=None):
    entries = []
    if texts is None:
        return register(ax, entries, data, layout, priority, sizes)
    box = dict(boxstyle="round,pad=.23", fc="white", ec="none", alpha=.94) if boxed else None
    for i, (geom, text) in enumerate(zip(data.geometry, texts)):
        if not text or geom is None or geom.is_empty:
            continue
        color, offset, align, halo = "black", 0, "center", []
        if values is not None:
            if not np.isfinite(values[i]):
                continue
            poly = max(geom.geoms, key=lambda g: g.area) if geom.geom_type == "MultiPolygon" else geom
            # Bound work for narrow or highly detailed areas.
            x, y, X, Y = poly.bounds
            pt = (polylabel(poly, tolerance=max(X-x, Y-y)/150)
                  if poly.is_valid and poly.area and len(data) <= 150 and
                  min(X-x,Y-y) > max(X-x,Y-y)/100 else poly.representative_point())
            rgb = np.asarray(artist.to_rgba(values[i])[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
            if not boxed and linear @ [.2126, .7152, .0722] <= .179:
                color = "white"
            if not boxed and layout != "fixed":
                halo = [patheffects.withStroke(linewidth=2.2, foreground=(
                    "#19364b" if color == "white" else "white"))]
        else:
            pt, align, offset = geom, "bottom", np.sqrt(sizes[i])/2 + 3
            if not boxed:
                halo = [patheffects.withStroke(linewidth=2.5, foreground="white")]
        t = ax.annotate(text, (pt.x, pt.y), xytext=(0, offset), textcoords="offset points",
                    ha="center", va=align, color=color, weight="bold", fontsize=font_size,
                    bbox=box, path_effects=halo, zorder=8)
        entries.append((i, t))
    register(ax, entries, data, layout, priority, sizes)


def classified(values, breaks, cmap):
    cuts = np.asarray(breaks, dtype=float)
    if (cuts.ndim != 1 or not cuts.size or not np.isfinite(cuts).all()
            or np.any(np.diff(cuts) <= 0)):
        raise ValueError("breaks must contain finite, strictly increasing thresholds.")
    palette = ListedColormap(get_cmap(cmap)(np.linspace(0, 1, len(cuts)+1)))
    bounds = [np.nextafter(min(values.min(), cuts[0]), -np.inf), *cuts,
              np.nextafter(max(values.max(), cuts[-1]), np.inf)]
    names = [f"< {cuts[0]:g}", *[f"{a:g} – < {b:g}" for a,b in zip(cuts, cuts[1:])],
             f"≥ {cuts[-1]:g}"]
    handles = [Patch(facecolor=palette(i), edgecolor="#748792", label=name)
               for i, name in enumerate(names)]
    return palette, BoundaryNorm(bounds, palette.N, clip=True), handles


def point_sizes(data, column, marker_size):
    if not column:
        return np.full(len(data), marker_size), []
    if column not in data or not pd.api.types.is_numeric_dtype(data[column]):
        raise ValueError("size_column must identify a numeric column.")
    v = data[column].to_numpy(dtype=float, na_value=np.nan)
    if not len(v) or not np.isfinite(v).all() or (v < 0).any() or v.max() <= 0 or marker_size <= 0:
        raise ValueError("Use finite non-negative sizes, a positive maximum and positive marker_size.")
    scale = marker_size * 100 / v.max()
    positive = np.unique(v[v>0])
    ticks = positive[np.unique([0, len(positive)//2, len(positive)-1])]
    return v*scale, [(x, x*scale) for x in ticks]
