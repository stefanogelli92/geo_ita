# Map reference

See the [illustrated examples](../README.md#maps-and-visualisation) for
complete scripts, tables, static plots and two views of the interactive map.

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
  zero for absent numeric values by default. In 0.4.0rc2, join the data to
  your boundary table and use `plot_map` to show missing areas in grey.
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
interior representative point for speed. Label placement does not resolve
collisions. For many areas, provide a column with empty strings for labels to omit.

## Map points

`plot_point_map` accepts coordinate columns or point geometry. Use
`color_column` for categories or numeric values. Without `size_column`,
`marker_size` controls the common marker area. With `size_column`, areas
scale linearly up to `100 * marker_size` square points (600 by default).
Use finite non-negative values with at least one positive value. A zero
has no marker area. The scale is relative to the filtered dataset.
The same label options apply. `labels=True` uses the size column first,
then the colour column. Otherwise specify a field or template.

For an overlay, pass `ax` returned by `plot_map` and `overlay=True`.
The base layer needs a known CRS. For untagged polygons, supply the true
source CRS via `plot_map(..., crs="EPSG:32632")` if they use that projection.
The points are transformed into that CRS and the axes retain their extent.
The overlay does not add another basemap or clip to polygon interiors.
Filter points first if necessary. See the [worked example](../README.md#add-sites-to-a-regional-map).

For an interactive map, `plot_point_map_interactive` supports `info_dict`
and an optional table. The new options apply to static maps only.

## Sharing

Standard examples use local boundaries. An optional online basemap requires
the basemap extra and a network connection. Interactive HTML can contain
individual coordinates and values. Inspect the file before sharing it.
