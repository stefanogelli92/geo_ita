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
- Aggregate multiple rows per area. In 0.4.0rc1 the choropleth functions
  preserve geometry with `aggregate_function="sum"`. For ratios, sum
  the numerator and denominator separately before dividing.
- Choose how missing reports should appear. Traditional choropleths use
  zero for absent numeric values by default. In 0.4.0rc1, join the data to
  your boundary table and use `plot_map` to show missing areas in grey.
- For comparable static choropleths, set the same `min_value`, `max_value`
  and `color_scale`. Separate scales can obscure differences between years.

## Draw on existing boundaries

`plot_map` in 0.4.0rc1 expects polygons and a numeric column. It returns
Matplotlib axes and accepts `ax` for a custom layout, `cmap` for the palette
and `legend_label` for units. It sets the scale from each table independently.
Use `save_path` for a PNG or SVG and `show_plot=False` for batch exports.

## Map points

`plot_point_map` accepts coordinate columns or point geometry. Use
`color_column` for a category or numeric value. `marker_size` controls the
common marker size. For an interactive map, `plot_point_map_interactive`
supports `info_dict` and an optional table. Check the [API](api.md) for
the exact parameter names.

## Sharing

Standard examples use local boundaries. An optional online basemap requires
the basemap extra and a network connection. Interactive HTML can contain
individual coordinates and values. Inspect the file before sharing it.
