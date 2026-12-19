# Which sites are within 500 metres?

For a network of shops or service points, group nearby sites and estimate
residents within walking-distance-sized circles. Circles measure surface
distance, without street routing. Overlapping catchments can include the
same residents. Adding all estimates would double count them.

## Method

The previous implementation at `0e07eab` used Web Mercator buffers. We also
tested a single UTM zone (EPSG:32632) with a spatial index. The selected
implementation indexes Earth-centred WGS84 positions at zero elevation.
A straight chord is a lower bound on surface distance. Candidates pass a
second check using the ellipsoidal geodesic, with a 1 micrometre tolerance
at the inclusive boundary. Grouping merges connected components. Population
queries process the existing in-memory grid in blocks and sum cell weights.
Dense neighbourhoods can still require quadratic work.

GeographicLib generated 864 synthetic pairs around Palermo, Rome, Prato,
Milan, Bolzano and Lecce. For eight bearings, the distances were 0.1, 1
and 10 m inside and outside 100, 500 and 1,000 m. This deliberately tests
boundary sensitivity. It cannot estimate a general error rate.

| Distance formula | Missed inside | Included outside |
|---|---:|---:|
| EPSG:3857 planar | 432 | 0 |
| EPSG:32632 planar | 88 | 16 |
| WGS84 geodesic | 0 | 0 |

## Observed performance at 500 m

[Ministry of Health pharmacy CSV and selection date](benchmark-pharmacies.md).
Of 20,784 active rows on 18 December 2026, 18,941 had parseable coordinates
within global bounds. No address verification or identifier deduplication
was applied. Population uses the [HDX Italy 2020 grid](https://data.humdata.org/dataset/0eb77b21-06be-42c8-9245-2edaff79952f/resource/1e96f272-7d86-4108-b4ca-5a951a8b11a0/download/ita_general_2020_csv.zip),
SHA-256 `05c3b0a557c5db64e69f36c4757b5c911ae14b31a7bf7f14ae560260c5701a6c`.
Coordinates use float32 precision and positive weights rounded to tenths.
These are modelled 2020 counts around sites active in 2026.

| Workload | Previous s / extra MiB | UTM s / extra MiB | WGS84 s / extra MiB |
|---|---:|---:|---:|
| Group 18,941 rows | 0.478 / 71.19 | 0.024 / 3.10 | 0.100 / 2.79 |
| 426 sites, 663,760 cells near Florence and Prato | 1.542 / 95.68 | 0.380 / 1.48 | 0.835 / 9.55 |
| 32 sites, 48,874,545 cells across Italy | 5.885 / 930.22 | 24.835 / 29.21 | 1.945 / 11.48 |

Linux, Python 3.12.16, separate processes, median of three runs for the
first two workloads and one national run. RSS sampled every 2 ms can miss
brief peaks. Measurements exclude imports, downloads, grid loading and frame
construction. National total peak RSS was 1,836.61 MiB before and 926.42 MiB
after. Timings compare complete implementations including different candidate
filters. [Raw runs and package versions](assets/distance-benchmark.json).

The number of groups changed from 12,333 to 11,533. A separate longitude
sweep checked candidates within 0.02 degrees on each axis using the same
WGS84 inverse formula. It compared whole group memberships and total integer
weights summed from tenths. Differences against that reference were:

| Method | Rows with different group members | Regional totals | National sample totals |
|---|---:|---:|---:|
| Previous | 3,680 | 422 | 30 |
| UTM | 8 | 25 | 10 |
| WGS84 | 0 | 0 | 0 |

This cross-check validates spatial filtering and sums for the supplied data.
It does not establish address accuracy or actual resident counts.

## Optional reproduction in PowerShell

Save the linked pharmacy CSV as farmacie.csv and the HDX archive as hdx.zip.
Use an empty working directory for generated parts and results, outside the
repository. Run these commands from the repository root with its environment
active. Only load pickle parts you generated yourself.

```powershell
python -m pip install psutil
python -m examples.benchmark_distances.accuracy
python -m examples.benchmark_distances.prepare ../hdx.zip ../hdx_parts
New-Item -ItemType Directory ../perf
foreach ($case in 'groups','regional','national') {
    python -m examples.benchmark_distances.run --pharmacies ../farmacie.csv --parts ../hdx_parts --case $case --output "../perf/new-$case-1"
}
python -m examples.benchmark_distances.check ../farmacie.csv ../hdx_parts ../perf
```

For UTM add `--method utm` and use the prefix `utm-`. For the baseline run
the same run.py by absolute path with PYTHONPATH pointing at a separate
checkout of 0e07eab and prefix `old-`. Repeat groups and regional with
suffixes 2 and 3. National points are 32 evenly spaced row positions in CSV
order. Regional queries use 10.7–11.5 E and 43.6–44.05 N, with 0.05 degrees
of extra grid coverage on each side.
