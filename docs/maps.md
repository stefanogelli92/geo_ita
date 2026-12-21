# Map reference

See the [illustrated examples](../README.md#maps-and-visualisation) for
complete scripts, tables, static plots and an interactive selector.

## Choose the input

Use an administrative function to look up polygons from names or ISTAT codes.
Use `plot_map` when the polygons are already in your table. Both return axes
that you can pass to `plot_point_map(..., ax=ax, overlay=True)`.
The static numeric functions share scales and labels. Administrative maps
also retain `print_labels`, `labels_size`, `min_value`, `max_value` and
`color_scale`. Explicit `labels`, `label_size`, `vmin`, `vmax` and `cmap`
take precedence. The interactive functions keep their existing API.

## Choose a geographic level

| Level | Static function | Location argument |
|---|---|---|
| Municipality | `plot_choropleth_map_comunale` | `comune_column` |
| Province | `plot_choropleth_map_provinciale` | `provincia_column` |
| Region | `plot_choropleth_map_regionale` | `regione_column` |

For each static function, pass the table, the location column and
`color_column`. For its `_interactive` variant, pass `color_columns` as a
column, list or dictionary of labels. A region can be filtered with
`filter_regione`. Use `filter_provincia` or `filter_comune` for finer areas.
Choose a filter level supported by the selected boundaries.

## Prepare the indicator

- Use an ISTAT code when names may be ambiguous. Check unmatched rows first.
- Aggregate multiple rows per area. In 0.4.0rc2 the choropleth functions
  preserve geometry with `aggregate_function="sum"`. For ratios, sum
  the numerator and denominator separately before dividing.
- Choose how missing reports should appear. Traditional choropleths use
  zero for absent numeric values by default. Use `fillna=None` for grey missing areas on static numeric maps.
- For comparable static choropleths, set the same `min_value`, `max_value`
  and `color_scale`. Separate scales can obscure differences between years.

## Draw on existing boundaries

Use `plot_map(areas, column)` with one row per polygon or multipolygon and
a numeric indicator. It returns Matplotlib axes. Set `ax` for a custom layout,
`cmap` for the palette and `legend_label` for units. Missing and infinite
observations are grey and have no label. Zero is a valid observation.

| Option | Effect |
|---|---|
| `labels=True` | Print the mapped value. Default is off. |
| `labels="region"` | Display a column independently of the colour. |
| `labels=["region", "total"]` | Place fields on separate lines. |
| `labels="{region}\n{rate:.1f}%"` | Format named fields. Store 3.5 for 3.5%. A missing field value suppresses this label. |
| `label_size=11`, `label_box=False` | Font size in points and optional white box. Unboxed polygon text uses automatic black or white contrast. |
| `breaks=[3, 4]` | Create three bands. Each threshold belongs to the higher band. Supply finite increasing thresholds. |
| `vmin=0, vmax=1500` | Fix continuous colour limits. Omit for automatic limits. Incompatible with breaks. |

Use `save_path` for an image and `show_plot=False` for batch exports.
Polygon labels use the largest part of each geometry. Large layers use an
interior representative point for speed. Use a column with empty strings to skip selected labels.

## Map points

`plot_point_map` accepts coordinate columns or point geometry. Use
`color_column` for categories or numeric values. Without `size_column`,
`marker_size` controls the common marker area. With `size_column`, areas
scale linearly up to `100 * marker_size` square points (600 by default).
Use finite non-negative values with at least one positive value. A zero
has no marker area. The scale is relative to the filtered dataset.
The same label options apply. `labels=True` uses the size column first,
then the colour column. Otherwise specify a field or template.

For an overlay, pass `ax` returned by a static polygon map and `overlay=True`.
The base layer needs a known CRS. For untagged polygons, supply the true
source CRS via `plot_map(..., crs="EPSG:32632")` if they use that projection.
The points are transformed into that CRS and the axes retain their extent.
The overlay does not add another basemap or clip to polygon interiors.
Filter points first if necessary. See the [worked example](../README.md#add-sites-to-a-regional-map).

For an interactive map, `plot_point_map_interactive` supports `info_dict`
and an optional table. Pass `ax=view, overlay=True` to add sites to any
interactive administrative view or density grid. A standalone point map
shows a site table by default. Overlays default to `table=False`.
Use `labels` for text or templates and `size_column` for proportional area.
Click the layer legend to hide sites and labels together. Automatic collision
placement is limited to static maps. Set `show_plot=False` on intermediate
calls and `save_path` on the last one. The HTML embeds Bokeh and data.
Only enable `add_map_background=True` on the base view if online tiles are
acceptable. Site coordinates, labels, size and colour fields travel in the
file. Supply `info_dict` to select additional public fields. By default the
first ten columns are considered. Check exported data before sharing.

Both point functions accept `input_crs`. For geographic columns use
longitude and latitude in degrees. Projected columns should specify their
CRS explicitly to avoid legacy inference using ISTAT boundaries.

## Label placement

The following example uses simulated orders in Lombardy. Both images use
the same points, labels, priority and extent. The first keeps all labels
in place. The second moves the text and adds leader lines.

```python
import pandas as pd
import matplotlib.pyplot as plt
from geo_ita.plot import plot_point_map

sites = pd.DataFrame({
    "lon": [9.07,9.12,9.18,9.20,9.24,9.27,9.31,9.34,9.40,9.47,9.53,9.67],
    "lat": [45.51,45.46,45.52,45.47,45.50,45.43,45.49,45.56,45.54,45.44,45.57,45.69],
    "site": list("ABCDEFGHIJKL"),
    "orders": [82,55,96,39,73,28,40,61,23,63,46,87],
})
for mode in ["fixed", "move"]:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=110)
    fig.subplots_adjust(left=.03, right=.97, top=.97, bottom=.08)
    plot_point_map(sites, longitude_column="lon", latitude_column="lat",
                   filter_regione="Lombardia", color="#006c76", marker_size=55,
                   labels="Site {site} · {orders}", label_priority="orders",
                   label_layout=mode, ax=ax, show_plot=False)
    fig.savefig(f"docs/assets/guide-{mode}.png")
    plt.show()
    plt.close(fig)
```

| Fixed | Move |
|---|---|
| <img src="assets/guide-fixed.png" width="430" alt="Site labels overlap near Milan."> | <img src="assets/guide-move.png" width="430" alt="Nearby sites with separate text and leader lines."> |

| `label_layout` | Rule |
|---|---|
| `"move"` (default) | Try the initial position and nearby alternatives. |
| `"auto"` | Try local moves, then lanes at the edges of the axes. |
| `"outside"` | Use edge lanes only, inside the existing axes. |
| `"hide"` | Keep only labels that fit in their initial positions. |
| `"fixed"` | Keep the original text positions even if labels overlap. |

The default for **enabling** labels is unchanged. Set `labels=True` or supply
a field or template on point maps and `plot_map`. Administrative functions
retain the original implicit positive-value labels. Use `labels=True` explicitly
to include zero and negative values. Aggregate additional label fields yourself
when several rows refer to the same area.

`label_priority` is an optional numeric column. Larger values go first, ties
follow drawing order and missing priorities go last. Fixed labels take precedence.
The shared layout considers geo_ita labels on the same axes, markers from the
point layer and legends. If no placement fits, the label is omitted. The feature
remains visible. After `ax.figure.canvas.draw()`, inspect `ax.texts` and
`text.get_visible()` to audit which labels were drawn.

Placement uses the actual renderer at draw time. Font metrics, output format
and figure dimensions affect the result. It cannot guarantee that leader lines
never intersect. Above 400 labels, the search checks fewer offsets and skips
line intersection tests. For thousands of locations, label a subset, zoom in
or use the interactive point map. Run `python -m examples.label_layout`
to reproduce these images.

## Point density

Use `plot_density_map` for both views. The default counts rows per grid
cell. A numeric `weights` column sums non-negative values instead.
Duplicate locations retain all contributions. The legend can be customised
with `legend_label`. Use `ax`, `show_plot=False`, `save_path`, `vmin`,
`vmax`, `cmap` and `log_scale` as needed. Returned axes support point overlays.

- Input can be a pandas or Polars table with lon/lat or longitude/latitude,
  named columns via `longitude_column` and `latitude_column`, or point
  geometry with a CRS. Specify `input_crs` for projected coordinate columns.
  Invalid coordinates trigger a warning. Missing values in unrelated fields
  have no effect. Weights must be finite and non-negative on all rows.
- The default extent is Italy. Set `territory` and `level` as in
  [coverage](coverage.md), or supply one of `filter_comune`,
  `filter_provincia`, `filter_regione`. Overlapping boundaries are combined
  before selecting points. No selected points raises a ValueError.
- `method="grid"` uses fixed cells aligned to EPSG:3035. `cell_m` sets the
  side length. Omit it for an extent-based resolution. Compare grids using
  the same cell size and colour limits. The grid is limited to 2 million
  cells. Boundary cells show the selected total without area compensation.
- `method="smooth"` applies a Gaussian filter to the grid and divides by
  cell area in km². `sigma_m` is the standard deviation, defaulting to three
  cells. Choose a cell size smaller than sigma. There is no edge correction.
  Summing displayed intensities does not recover the input total.
- The former internal `color_column` parameter aliases `weights`. The old
  `bw_method` parameter selects an approximate isotropic bandwidth for
  numeric factors, Scott or Silverman. Use `sigma_m` for a reproducible metric
  scale. The new implementation uses SciPy instead of geoplot and differs
  from its former KDE. `add_map_background=True` needs the basemap extra
  and network access. Set `alpha` below 1 to see tiles beneath the density.

## Coverage zones

Call `coverage(..., mode="area", return_geometry=True)` before `plot_coverage`.
Pass optional `sites` with `lon` and `lat`, or specify the coordinate
columns. The map reuses the supplied result. Use the same sites as in
the calculation. The colour keys are `uncovered`, `exclusive` and `overlap`.

## Sharing

Standard examples use local boundaries. An optional online basemap requires
the basemap extra and a network connection. Interactive HTML can contain
individual coordinates and values. Inspect the file before sharing it.

## Reuse a density grid

`DensityGrid` uses the same calculation options as the static density map.
Use `xy=("x", "y"), crs=32632` for projected columns. Choose the input
and query CRS independently. Pass a GeoSeries or GeoDataFrame with a CRS
as `territory` to work without the registry. Named territories require it.
Specify grid options once when constructing the grid.

`grid.sample(sites)` reads the containing cell without interpolation.
`enrich(sites, density=grid, density_column="orders_km2")` attaches the
same values to pandas or Polars rows. Optionally add `comune="city"`
for registry enrichment. Duplicate rows and order are retained.
Missing or invalid positions and sites outside the territory yield
NaN or null. Empty cells inside the territory have zero in grid mode.
Grid totals are per cell. Smoothed values are per square kilometre.
Source sites contribute to their own cells. Smoothing has no edge
correction. The interactive raster masks cells by their centre, so a
boundary cell can be hidden even if a site just inside it is valid.
Use the sampled site value for such comparisons.
