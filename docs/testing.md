# Testing

## Offline regression suite

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q Test/unit
```

The new `Test/unit/` suite does not download data, call external APIs, or open plots.
It checks utility behaviour, source compilation, security regressions, locality matching with synthetic registries, spatial joins with synthetic geometries, and mocked web search.
GitHub Actions runs this suite on Python 3.10 and 3.11.

## Existing integration suite

The original `Test/` directory is retained. It includes tests requiring prepared
ISTAT datasets, population-density files, geocoding, web access or plotting.
Run individual cases only in a separate environment with trusted data, e.g.:

```bash
python -m unittest discover -s Test -p test_data_enrichment.py
```

The legacy web-search test is skipped unless both `GEO_ITA_RUN_WEB_TESTS=1` and `GEO_ITA_BRAVE_API_KEY` are set. Some other legacy tests access live services and some update local data. Review them before
running; back up `geo_ita/data_sources/`. The integration suite is not run automatically
by the offline workflow.

## Local integration checks (no external calls)

With the full requirements installed and the recovered trusted data present:

```bash
python -m pip install -r requirements.txt -r requirements-test.txt
python -m pytest -q Test/integration
```

The three checks exercise the actual public locality matcher with the real registry,
data quality and distance grouping. The two optional real-boundary checks in
`Test/unit/` skip on source-only clones. Legacy destructive refresh tests require
`GEO_ITA_RUN_DATA_UPDATE_TESTS=1`; use only on a disposable data copy.

## Next validation pass

- Rebuild and install a wheel in a clean environment.
- Verify the source-only data bootstrap and record dataset versions.
- Replace live service calls in unit tests with mocked responses.
- Expand deterministic fixtures to the full matching and data quality pipeline.
- Build the national locality index and validate coverage, homonyms and accuracy on real data.
- Verify PBF ingestion with a small real extract.
- Verify public examples and legacy tests against the installed package.
