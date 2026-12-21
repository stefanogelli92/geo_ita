# Public API reference

## Density at query locations

- `geo_ita.spatial.DensityGrid(frame, *, weights=None, territory=None, level="comune", method=None, cell_m=None, sigma_m=None, xy=None, crs=None, geometry_column=None, bw_method=None)`
- `grid.sample(frame, *, xy=None, crs=None, geometry_column=None)` returns a NumPy array in input order.
- `geo_ita.plot.plot_density_map_interactive(grid, *, title=None, fig_size=(660, 600), cmap="YlGnBu", legend_label=None, save_path=None, show_plot=True)`
- See [sampling and units](maps.md#reuse-a-density-grid).

## Network coverage

See [coverage](coverage.md) for target, weighted, population and land area
coverage with shared or individual service radii.

## Cross-table proximity

See [geo_ita.spatial](spatial.md) for nearest neighbours, radius joins,
multi-radius summaries and reusable target indexes.


Signatures reflect the local source snapshot. Data-dependent methods require prepared ISTAT data.

## `geo_ita.data`

- `get_comuni_list()`
- `get_province_list()`
- `get_regioni_list()`
- `get_df_comuni()`
- `get_df_province()`
- `get_df_regioni()`
- `get_high_resolution_population_density_df()`
- `update_data_istat(year=None, *, dry_run=False)` returns a report dictionary.
- `validate_data_istat()` checks installed files offline and returns a report dictionary.

See [ISTAT updates](istat-update.md) for the selection policy and report fields.

## `geo_ita.data_enrichment`

### `AddGeographicalInfo`

The most detailed supplied level determines the identity being matched. All
supplied province and region values constrain the candidate set, including
when matching by ISTAT code. Context can be a name, code or (for provinces)
abbreviation. Missing context is unrestricted; contradictory or unknown context
leaves the record unresolved. Context is evaluated against the installed
current registry, not a reconstruction of past administrative divisions.
Matching never chooses an arbitrary official homonym. Optional localities and
similarity are weaker evidence; review proposals before using them.


- `__init__(self, df: pd.DataFrame)`
- `set_comuni_tag(self, column_name: str)`
- `set_province_tag(self, column_name: str)`
- `set_regioni_tag(self, column_name: str)`
- `run_simple_match(self)`
- `get_not_matched_list(self)`
- `get_n_not_matched(self)`
- `run_find_frazioni_local(self, path=None)`
- `run_find_frazioni(self, *, allow_external_services=False)`
- `run_find_frazioni_on_web(self, n_url_read: int=1)`
- `get_result(self, add_missing: bool=False, drop_not_match: bool=False, suffix: Optional[str]=None, handle_duplicate_column: str='error', include_diagnostics: bool=False)`
- `run_similarity_match(self, unique_flag: bool=False, threshold=cfg.min_acceptable_similarity)`
- `get_similarity_result(self)`
- `accept_similarity_result(self)`
- `use_manual_match(self, manual_dict: Dict[str, str])`

- `get_geo_info_from_comune(comune: str, provincia: str=None, regione: str=None, flag_find_frazioni: bool=True, *, allow_external_services: bool=False)`
- `get_geo_info_from_regione(regione: str)`
- `get_geo_info_from_provincia(provincia: str, regione: str=None)`
- `get_city_from_coordinates(df: pd.DataFrame, latitude_column: Optional[str]=None, longitude_column: Optional[str]=None, geometry_column: Optional[str]=None, suffix: Optional[str]=None, handle_duplicate_column: str='error', include_code: bool=False)`
- `get_coordinates_from_address(df: pd.DataFrame, address_column: str, comune_column: Optional[str]=None, provincia_column: Optional[str]=None, regione_column: Optional[str]=None, n_url_read: int=1, suffix: Optional[str]=None, handle_duplicate_column: str='error')`
- `get_address_from_coordinates(df: pd.DataFrame, latitude_column: Optional[str]=None, longitude_column: Optional[str]=None, geometry_column: Optional[str]=None, suffix: Optional[str]=None, handle_duplicate_column: str='error')`
- `aggregate_point_by_distance(df: pd.DataFrame, distance_in_meters: Union[int, float], latitude_column: str=None, longitude_column: str=None, geometry_column: str=None, output_column: str='aggregation_code', input_crs=None)`
- `get_population_nearby(df: pd.DataFrame, radius: Union[int, float], latitude_column: str=None, longitude_column: str=None, geometry_column: str=None, output_column: str='population', input_crs=None)`

### `GeoDataQuality`

See [row counts, offline lookup and diagnostics](quality-offline.md) for examples and migration notes.

- `__init__(self, df: pd.DataFrame)`
- `set_unique_key_column(self, column_name: str)`
- `set_comuni_tag(self, column_name: str)`
- `set_province_tag(self, column_name: str)`
- `set_regioni_tag(self, column_name: str)`
- `set_country_tag(self, column_name: str)`
- `set_latitude_longitude_tag(self, longitude_column: Optional[str]=None, latitude_column: Optional[str]=None, geometry_column: Optional[str]=None)`
- `set_istat_tags(self, *, comune=None, provincia=None, regione=None, sigla=None)`
- `set_cap_tag(self, column_name, reference=None, *, boundaries=None)`
- `start_check(self, *, allow_external_services=False)`
- `get_results(self, distinct=False, *, all_rows=False)`
- `get_summary(self)`
- `plot_result(self, background_color: str='white', text_color: str='black', title: str='Geographical DataQuality', subtitle: str=None, save_in_path: Union[str, Path]=None, distinct: bool=False, add_map_background: bool=False)`

## `geo_ita.plot`

All static polygon and point functions accept `label_layout` and `label_priority`. See [placement options](maps.md#label-placement). Static administrative maps return Matplotlib axes.

- `plot_density_map(df0, *, territory=None, level="comune", method=None, weights=None, cell_m=None, sigma_m=None, **options)` returns Matplotlib axes. See [point density](maps.md#point-density).
- `plot_coverage(area, *, sites=None, longitude_column="lon", latitude_column="lat", ax=None, title=None, show_plot=True, save_path=None, dpi=150, colors=None, show_legend=True)` renders precomputed coverage zones.
- `plot_map(areas, column, *, title=None, legend_label=None, cmap="YlGnBu", save_path=None, show_plot=True, ax=None, labels=False, label_box=False, breaks=None, vmin=None, vmax=None, crs=None, label_size=11, label_layout="move", label_priority=None)` returns a Matplotlib Axes. See [map examples](maps.md).
- `plot_choropleth_map_regionale(df: pd.DataFrame, regione_column: str, color_column: str, **kwargs)`
- `plot_choropleth_map_provinciale(df: pd.DataFrame, provincia_column: str, color_column: str, **kwargs)`
- `plot_choropleth_map_comunale(df: pd.DataFrame, comune_column: str, color_column: str, **kwargs)`
- `plot_choropleth_map_comunale_interactive(df: pd.DataFrame, comune_column: str, color_columns: Union[str, list, dict], **kwargs)`
- `plot_choropleth_map_provinciale_interactive(df: pd.DataFrame, provincia_column: str, color_columns: Union[str, list, dict], **kwargs)`
- `plot_choropleth_map_regionale_interactive(df: pd.DataFrame, regione_column: str, color_columns: Union[str, list, dict], **kwargs)`
- `plot_point_map(df0: pd.DataFrame, latitude_column: Optional[str]=None, longitude_column: Optional[str]=None, geometry_column: Optional[str]=None, filter_comune: Union[str, List[str]]=None, filter_provincia: Union[str, List[str]]=None, filter_regione: Union[str, List[str]]=None, color_column: Optional[str]=None, color: Optional[str]=None, ax=None, title: Optional[str]=None, title_size: float=20, legend_font: Union[int, float]=None, show_colorbar: bool=True, marker: str='o', marker_size: int=6, marker_alpha: float=1, save_path: Union[str, Path]=None, add_map_background: bool=False, show_plot: bool=True, dpi: int=100, *, size_column=None, labels=False, label_box=False, label_size=11, label_layout="move", label_priority=None, overlay=False, input_crs=None)`
- `plot_point_map_interactive(df0: pd.DataFrame, latitude_column: str=None, longitude_column: str=None, geometry_column: str=None, filter_comune: Union[str, List[str]]=None, filter_provincia: Union[str, List[str]]=None, filter_regione: Union[str, List[str]]=None, color_column: str=None, info_dict: Dict[str, str]=None, title: str=None, table=None, width: int=1500, height: int=800, save_path: Union[str, Path]=None, show_plot: bool=True, add_map_background: bool=False, *, ax=None, overlay=False, size_column=None, labels=False, color="#df5b29", marker_size=9, layer_name="Sites", input_crs=None)`

## Distance semantics

Both distance functions write the requested output column on the input frame,
preserving row order, duplicate rows and index labels. Group IDs start at zero
in first appearance order. Groups are transitive. A zero threshold groups
coincident points. The population radius must be at least 50 metres. A grid
point contributes its entire weight to each matching query. Totals are
truncated to whole residents after summation. Valid points outside coverage
return zero, which does not establish that the area is uninhabited. Missing,
non-finite or out-of-range WGS84 coordinates receive NA.

Supply latitude and longitude columns together, or a point geometry column.
For projected columns use latitude_column for y and longitude_column for x,
e.g. `input_crs="EPSG:32632"`. A declared geometry CRS takes precedence and a
conflicting explicit CRS raises ValueError. Unlabelled values default to WGS84
degrees with legacy inference for typical Italian projected coordinates.
Specify the CRS to avoid ambiguous inference. For non-points the representative
location is the Web Mercator centroid. Pass points for precise control.

The [distance benchmark](distance-benchmark.md) documents the change from
planar distances and the limits of population estimates.

## Batch API

See [postal and batch checks](postal-batch.md) for input formats and evidence.

- `geo_ita.batch.enrich(frame, *, comune=None, provincia=None, regione=None, diagnostics=False, suffix=None, density=None, density_column="density", xy=None, crs=None, geometry_column=None)`
- `geo_ita.batch.check_quality(frame, *, comune=None, provincia=None, regione=None, cap=None, reference=None, longitude=None, latitude=None, boundaries=None, codice_comune=None, codice_provincia=None, codice_regione=None, sigla=None)`
- `geo_ita.postal.PostalIndex(source=None).status(value, code=None)`
