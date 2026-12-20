# Network coverage

`geo_ita.spatial.coverage` measures what a set of facilities can reach. It
counts a covered location or area once, regardless of how many facilities reach
it. Radii are geodesic distances in metres. They describe reach in a straight
line along the ellipsoid, without roads, barriers, opening hours or capacity.

## Choose a denominator

| Mode | Denominator | Main unit |
|---|---|---|
| `targets` (default) | Valid target rows inside the optional territory | Rows or sum of the selected weight column |
| `area` | Union of the selected boundaries | Square kilometres |
| `population` | Sum of residents assigned to grid centres inside the selected boundaries | Estimated residents |

Pass facilities as the first argument. A reusable `SpatialIndex` also works.
Set `radius=3000` for one shared distance or `radius="range_m"` for a column of
individual distances. A zero radius covers coincident points and no area.
Radii and weights must be finite and non-negative. Assign each location its
own row. Repeated rows represent separate facilities or separate targets.

## Select a territory

Use `territory="Italia"`, an exact name, an ISTAT code, or a list of areas at
one level. Set `level="comune"` (default), `"provincia"` or `"regione"`.
Names ignore case and outer spaces. A province abbreviation also works.
Use an ISTAT code to distinguish namesakes. Pass a polygon GeoSeries or
GeoDataFrame with a CRS for a custom study area in Italy. The territory
limits what counts in the denominator. A facility just outside the boundary
can still cover locations inside it.

## Read the result

- `summary` is a dictionary. The total consists of uncovered, exclusive
  (one facility) and overlap (at least two facilities). Covered equals
  exclusive plus overlap. The percentage ranges from 0 to 100 and is
  `None` if the denominator is zero.
- `by_source` has one row per facility. Covered equals exclusive plus
  shared. Adding all shared values counts overlaps repeatedly. Use the
  network summary for the union. Exclusive measures the coverage lost if
  this facility alone closed and every other radius stayed the same.
- `by_target` is available in targets mode. It shows the number of sources,
  the nearest covering source and its distance. `nearest_distance_m` includes
  even a closer facility whose service radius is too small. When no facility
  covers a target, `source_row` and `distance_m` are missing.
- In area mode, `return_geometry=True` adds `geometries`, a GeoDataFrame
  with three non-overlapping zones in ETRS89 / LAEA Europe (EPSG:3035).
  The zones include any empty categories. Use `.to_crs(4326)` for a web map.

For point tables use `lon` and `lat`, or `longitude` and `latitude`.
For other columns set `source_xy` and `target_xy` in x/y order with
`source_crs` and `target_crs` if needed. WGS84 is the default.
Set `xy` and `crs` when building a reusable index. Pandas and eager Polars
are supported. Each output table follows the type of its corresponding input.
Row numbers are zero-based positions. Invalid facilities stay in the output
with missing measures. Invalid targets and those outside the study area stay
visible but do not enter the denominator. Weights must be valid on all rows.

## Precision, sources and scale

Area mode samples each geodesic circle with `vertices=360` boundary points.
Increase the number to check sensitivity. Polygons are clipped and combined
in an equal-area projection. The area may differ slightly from registry totals.
Invalid boundaries are repaired in memory for the operation. For large networks
the work grows with the number and complexity of intersecting circles.

Population mode accepts the [HDX Italy 2020 archive](https://data.humdata.org/dataset/0eb77b21-06be-42c8-9245-2edaff79952f/resource/1e96f272-7d86-4108-b4ca-5a951a8b11a0/download/ita_general_2020_csv.zip)
as `grid="hdx.zip"`. A local CSV or single-CSV ZIP is read in chunks. The
original HDX fields use the library's coordinate precision and rounding to
tenths of a resident. For a prepared grid, provide `Lon`, `Lat` (WGS84)
and `Population` (residents per cell, not density per km²). Omitting `grid`
uses the existing population loader. On first use it may download and unpack
a large file and load the national grid into memory.

Cell centres on a boundary count as inside. The denominator uses only the
grid provided. Zero population cells do not affect totals and are omitted
from cell counts. The population summary's `count_pct` refers to positive
cells, while `coverage_pct` refers to residents. No cell-level table is
retained. A 2020 population estimate under 2026 boundaries describes a
scenario, not the current census or the number of actual service users.
