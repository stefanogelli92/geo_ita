# Changelog

## 0.4.0rc6 — 2026-12-21

- Plot longitude and latitude overlays without loading the ISTAT registry for CRS detection.
- Reuse DensityGrid across static maps, interactive maps and batch enrichment.
- Add interactive site overlays, proportional markers, labels and offline HTML export.

## 0.4.0rc5 — 2026-12-21

- Expose plot_density_map for grid totals and Gaussian intensity with metric controls.
- Draw area coverage results with plot_coverage and optional site markers.
- Demonstrate and test point overlays on regional, provincial and municipal maps.

## 0.4.0rc4 — 2026-12-21

- Move static labels at draw time, with optional priorities, leader lines and placement rules.
- Share numeric colour scales and annotations between administrative and polygon maps.
- Fix numeric ISTAT filters, support grey missing values and return axes for overlays.

## 0.4.0rc3 — 2026-12-21

- Add optional field labels, templates, thresholds and shared colour limits to static maps.
- Scale marker area by a column and overlay points on existing polygon axes with CRS conversion.
- Include reproducible delivery, return rate and staffing examples.

## 0.4.0rc2 — 2026-12-20

- Measure coverage across overlapping sites for land area, population or weighted targets.
- Support per-site radii, reusable indexes, optional territory filters and exportable coverage zones.
- Add a worked comparison of area and population using the same service locations.

## 0.4.0rc1 — 2026-12-20

- Add offline nearest-neighbour searches, radius joins and cumulative or disjoint summaries for pandas and Polars.
- Reuse a target index and verify distances on the WGS84 ellipsoid.
- Update the guide with national logistics examples and rendered results.

## 0.3.0rc3 — 2026-12-20

- Introduce plot_map for numeric polygon maps, with units and missing values.
- Preserve boundaries when aggregating repeated areas in choropleths.
- Use dated cadastral continuity and exact names to interpret reused codes in joint checks.
- Expose point conflicts, retaining checks on missing coordinates.
- Add a beginner guide and tested mapping examples.

## 0.3.0rc2 — 2026-12-20

- Keep inconclusive postal comparisons visible without counting them as errors.
- Preserve geographic conflicts when a CAP fits one of the disputed municipalities.
- Recheck the full pharmacy dataset and document the outstanding issues.

## 0.3.0rc1 — 2026-12-20

- Check separate ISTAT identifiers alongside place names, coordinates and optional CAP.
- Report municipality candidates independently of field-level proposals. Every flagged field needs a proposal for a row to count as solved.
- Propose a unique CAP only with corroborating evidence. Keep unresolved postal issues open.
- Handle missing coordinates, province abbreviations and autonomous province labels in region data.
- Add a full-population pharmacy case study with a second validation pass.

## 0.2.0 — 2026-12-20

- Added batch municipality matching and quality checks for pandas and optional Polars DataFrames.
- Added a bundled Garda Informatica CAP table dated 18 December 2026. A CAP column activates postal checks. A local crosswalk or licensed polygons can supplement the offline data.
- Added conflict review and an audit field for rejected municipality suggestions. Existing calls without a CAP column keep their previous behavior.
- Added independent CAP refresh and offline validation to the ISTAT command.
- Added a reproducible batch benchmark and pharmacy comparison.

Users testing 0.2.0rc1 can pass reference=False for format-only checks. The default now checks the active offline crosswalk.

## 0.1.0

- Prepared the offline ISTAT snapshot, administrative history, local matching, quality checks and batch performance improvements.
