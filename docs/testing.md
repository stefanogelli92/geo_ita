# Testing

## Offline regression suite

```bash
python -m pip install -r requirements.txt -r requirements-test.txt
python -m pytest -q Test/unit
```

The new `Test/unit/` suite does not download data, call external APIs, or open plots.
It checks utility behaviour, source compilation, security regressions, locality matching with synthetic registries, spatial joins with synthetic geometries, and mocked web search.
Run locally on Python 3.12.

## Existing integration suite

The original `Test/` directory is retained. It includes tests requiring prepared
ISTAT datasets, population-density files, geocoding, web access or plotting.
Run individual cases only in a separate environment with trusted data, e.g.:

```bash
python -m unittest discover -s Test -p test_data_enrichment.py
```

The legacy web-search test is skipped unless both `GEO_ITA_RUN_WEB_TESTS=1` and `GEO_ITA_BRAVE_API_KEY` are set. Some other legacy tests access live services and some update local data. Review them before
running; back up `geo_ita/data_sources/`. The default pytest configuration selects Test/unit only.

## Local integration checks (no external calls)

With the full requirements installed and the recovered trusted data present:

```bash
python -m pip install -r requirements.txt -r requirements-test.txt
python -m pytest -q Test/integration
```

The integration suite uses the prepared ISTAT registry, geometry and history.
Use the 2026 reference for the historical regression fixtures. The offline
tests exercise context conflicts, duplicate and null rows, an explicit mock
geocoder, inline HTML reports, the local map outline and diagnostic columns.
Two real-boundary checks in Test/unit skip when the data is absent.
Run all local checks from the repository root with:

```bash
python -m pytest -q Test/unit Test/integration
```

The legacy tests outside these directories can contact external services.
Keep any data refresh tests on a disposable snapshot.

## Distance regression tests

Run `python -m pytest -q Test/unit/test_distances.py` for offline threshold,
CRS, duplicate, chaining, blocking and population checks. The optional
[performance benchmark](distance-benchmark.md) requires separate datasets.

## ISTAT refresh

`python -m pytest -q Test/unit/test_istat_update.py` checks isolated publication,
recovery, year selection, SDMX observations and inconsistent aggregates offline.
Run `python -m tools.update_istat --check` to validate the installed snapshot.
For a live preview, use `python -m tools.update_istat --dry-run`. See the
[update guide](istat-update.md) before publishing a different year.

## Release checks

Install the optional engine with `python -m pip install "polars>=1.24,<3"`
for both backends. Run `python -m pytest -q Test/unit Test/integration` with
the 2026 registry available. The offline GitHub Actions workflow runs only the
unit suite, including a packaged CAP lookup, on Ubuntu 3.11 and Windows 3.12.
The separate wheel smoke test disables networking and starts with an empty
data home. See [distribution](distribution.md).

Run `python -m examples.check_postal` with or without `--polars`. Supply a
local Garda ZIP as a positional argument to override the active reference.
