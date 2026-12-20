# Matching customer records in batches

The default enrichment path matches each distinct combination of geographic
fields once and stores a positional ID for each input row. It joins the small
mapping to the registry before expanding the results. Repeated customers
therefore retain their own payload, order and index. Filtering unmatched rows
or requesting additional registry rows still uses the general merge path.

## Results

| Workload | 0.1.0rc2 | 0.1.0 | Peak RSS before / after |
|---|---:|---:|---:|
| 1,000,000 synthetic rows, repeated city and province pairs | 3.108 s | 1.732 s | 795.6 / 680.5 MiB |
| 50,000 unique synthetic names absent from the registry | 5.194 s | 2.134 s | 569.1 / 511.5 MiB |
| 20,784 active pharmacy rows, diagnostics enabled | 2.299 s | 1.701 s | 484.2 / 484.4 MiB |

Synthetic timings and memory are medians of three independent processes per
version. The pharmacy run is a single regression check. Results depend on
hardware and input distributions. [Individual measurements](assets/matching-performance.json).

Python 3.12.16 on Linux, pandas 2.3.3, NumPy 1.26.4 and the same prepared
2026 data in both runs. The timer starts after input generation and covers
matcher construction, loading the registry, simple matching and result assembly.
Peak RSS includes imports, input preparation and the output frame. The first
offline setup of an installed wheel is excluded.

The repeated workload cycles through all municipalities, replaces every 100th
name with an unknown value and every 137th with a missing value. It returned
982,773 matched rows. The distinct workload returned zero matches. For each
workload all recorded output hashes agreed between versions. The pharmacy
CSV outputs, including diagnostic columns, were byte-identical. Simple matching
returned 20,639 matched rows. This count includes rows without a verified code
and uses no locality matching. For reconciliation accuracy and a different
evaluation subset see the [pharmacy benchmark](benchmark-pharmacies.md).

## Reproduction

Run each command in a fresh process from the checkout with the same active
reference. For a comparison use the same script and inputs in both checkouts.

```bash
python -m examples.benchmark_matching repeat
python -m examples.benchmark_matching distinct
python -m examples.benchmark_matching pharmacies --csv ../farmacie.csv --save ../results.csv
```

The optional CSV comes from the Ministry of Health snapshot linked in the
pharmacy benchmark. Use the same pandas version to compare output hashes.
The comparison covers in-memory batch enrichment only. Network downloads,
fuzzy matching, geocoding and ISTAT refreshes have separate costs.

## Text normalisation

The scalar name cleaner now uses Python's Unicode tables and explicit
conversions for selected non-decomposing characters. A comparison of 161,238
distinct names from local ISTAT, ANPR, OSM and pharmacy inputs found no changes
to cleaned values. The cleaner targets Italian place names. It does not provide
general transliteration for arbitrary scripts.
