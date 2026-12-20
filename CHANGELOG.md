# Changelog

## 0.2.0 — 2026-12-20

- Added batch municipality matching and quality checks for pandas and optional Polars DataFrames.
- Added a bundled Garda Informatica CAP table dated 18 December 2026. A CAP column activates postal checks. A local crosswalk or licensed polygons can supplement the offline data.
- Added conflict review and an audit field for rejected municipality suggestions. Existing calls without a CAP column keep their previous behavior.
- Added independent CAP refresh and offline validation to the ISTAT command.
- Added a reproducible batch benchmark and pharmacy comparison.

Users testing 0.2.0rc1 can pass reference=False for format-only checks. The default now checks the active offline crosswalk.

## 0.1.0

- Prepared the offline ISTAT snapshot, administrative history, local matching, quality checks and batch performance improvements.
