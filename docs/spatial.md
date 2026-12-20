# Proximity reference

Available in 0.4.0rc1. All functions use WGS84 surface distance in metres.
They work offline without the ISTAT registry, network calls or street data.

| Operation | Question | Result |
|---|---|---|
| `nearest(sources, targets, k=1, max_distance=None)` | Which targets are closest? | Up to k matches per source, ranked from 1 |
| `within_distance(sources, targets, radius=...)` | Which targets are in reach? | Every matching pair |
| `aggregate_nearby(sources, targets, radius=..., aggregation=None, bands=False)` | How many targets and what quantities are in reach? | One row per source and radius |
| `SpatialIndex(targets, xy=None, crs=None)` | Can I reuse the same locations? | Snapshot of the target table and its spatial index |

All options after the input tables are keyword-only.

## Inputs and outputs

- Pass pandas or eager Polars DataFrames. The source determines the output type.
  Coordinate search uses shared NumPy, SciPy and pyproj code. The optional
  aggregation step uses pandas for the selected target columns.
- Name coordinates `longitude` and `latitude` or `lon` and `lat`. To override
  the defaults, pass `source_xy=("x", "y")` or `target_xy=("lng", "lat")`.
  Geographic input defaults to EPSG:4326. Declare projected coordinates
  explicitly, for example `source_crs=32632` for WGS84 / UTM zone 32N.
- Pass an index as the second argument to reuse the same targets. Set `xy`
  and `crs` when constructing it. Rebuild after changing targets or measures.
  Select only needed columns before indexing a wide table.
- The link table includes `source_row`, `target_row`, `distance_m`, `rank`
  and `status`. Row numbers are positions starting at zero, even when
  pandas labels are duplicated. Use `reset_index(drop=True)` before mapping
  positions to arbitrary labels. Inputs are never changed.
- Duplicate targets count separately. Equal distances are ordered by input
  position. If you pass the same table twice, self matches are included.
- Missing, non-numeric or out-of-range source coordinates give `invalid_source`.
  A valid source with no eligible targets gives `no_match`. Both retain one
  row with null link fields. Filter to `matched` for an inner join.
  Invalid targets are skipped. Inspect `index.invalid_count` on a reusable index.

## Radii and measures

Radius searches include the boundary with a one-micrometre rounding tolerance.
The first radius may be zero. Supply a strictly increasing list for multiple
radii. For `[500, 2000]`, cumulative output covers 0–500 and 0–2,000 m.
With `bands=True`, the second row covers distances above 500 through 2,000 m.

`match_count` includes every matching target. Add measures with
`aggregation={"id": "count", "amount": ["sum", "mean", "max", "min"]}`.
The output names are `id_count`, `amount_sum` and so on. Count ignores null
values. Other reducers expect numeric values, with floating-point results.
Empty sums and counts are zero for valid sources. Other empty statistics are
missing. All statistics are missing for invalid sources.

## Scale and interpretation

A three-dimensional tree uses straight chord distances to find candidates.
An ellipsoidal distance check selects and ranks results. Nearest searches refine
all candidates inside a bound established by the first k chord neighbours.
Candidate batches limit temporary allocations, but one very dense neighbourhood
can exceed the batch target. A pair table can grow to the product of both table
sizes. Use aggregate_nearby for summaries without keeping all pairs.

These operations do not account for roads, elevation or driving times. For
network-wide coverage, avoid summing overlapping catchments. If each target is
to count once, query from those targets to the nearest facility within the limit.
