# Real-world benchmark — Italian pharmacy registry

## Goal and scope

Assess the reconciliation of geographic fields in a real, publicly available
registry, as a proxy for customer, supplier and site data in enterprise systems.
The objective is to evaluate matching and flag inconsistent records, not to
automatically correct the Ministry's dataset.

- Source: [Ministry of Health — Farmacie](https://www.dati.salute.gov.it/it/dataset/farmacie/),
  [18 December 2026 CSV](https://www.dati.salute.gov.it/sites/default/files/opendata/FRM_FARMA_5_20261218.csv).
- CSV SHA-256: `982276362f32135e70fff7f3dc154c21e37dca45c3293a1173fedc023e84cc3f`.
- Reference: local ISTAT 2026 registry (7,896 municipalities, 110 provinces,
  20 regions), official administrative variations, optional ANPR history and
  detailed municipality boundaries.
- Locality index: 196,251 named place records from Geofabrik Italy extract
  dated 17 December 2026, linked to the local ISTAT polygons.
  © OpenStreetMap contributors ([ODbL](https://www.openstreetmap.org/copyright)).
- 59,427 raw rows; 20,784 active rows on 18 December 2026 (20,783 distinct
  pharmacy identifiers). Duplicate identifiers were not silently removed.

The snapshot is fixed for this experiment. Changing the CSV, reference
registry, history or locality index may change the results.

## Evaluation protocol

1. Filter active records using the start and end validity dates.
2. Preserve the source fields `cod_farmacia`, `comune`, `sigla_provincia`,
   `frazione`, `cod_comune` and coordinates. Compare the independently
   generated predictions by original row, not by pharmacy ID.
3. For each matching experiment, hide the declared municipality code except
   in the code-only experiment. Use the declared current code or its unique
   official previous/current crosswalk as the comparison label.
4. Evaluate code matching, name with province, name with province + offline
   locality matching, locality with province, and spatial matching separately.
   No fuzzy suggestion acceptance or external API calls are used.
5. The simple baseline is normalized name + province; ambiguities remain
   unresolved. Compare against both the previous and revised implementation
   of geo_ita using identical input and reference files.
6. Classify results as *agreement*, *disagreement*, or *unresolved*. Report
   all three, not just concordance among resolved records.

The comparison code is available for 20,383 rows: 19,919 current and 464
official old identifiers with a unique crosswalk. The remaining 401 rows are
excluded from agreement denominators, not from overall coverage counts.

## Results

| Method | Comparable | Agreement | Disagreement | Unresolved | Agreement among resolved |
|---|---:|---:|---:|---:|---:|
| Exact current code | 20,383 | 19,919 | 0 | 464 | 100% |
| Historical code resolver | 20,383 | 20,383 | 0 | 0 | 100% |
| Exact name and province | 20,383 | 19,602 | 0 | 781 | 100% |
| Normalized name and province baseline | 20,383 | 20,222 | 0 | 161 | 100% |
| Municipality + province, before | 20,383 | 20,280 | 15 | 88 | 99.93% |
| Municipality + province, after | 20,383 | 20,258 | 0 | 125 | 100% |
| Municipality + province + OSM, before | 20,383 | 20,306 | 15 | 62 | 99.93% |
| Municipality + province + OSM, after | 20,383 | 20,284 | 0 | 99 | 100% |
| Locality + province, before | 3,307 | 121 | 155 | 3,031 | 43.84% |
| Locality + province, after | 3,307 | 121 | 18 | 3,168 | 87.05% |
| Locality + province + OSM, before | 3,307 | 2,112 | 223 | 972 | 90.45% |
| Locality + province + OSM, after | 3,307 | 2,199 | 91 | 1,017 | 96.03% |

The code resolver returned a code for 20,732/20,784 active rows, including
813 of 865 rows whose original code was absent from the current registry.
464 of these 813 are independently counted from the official crosswalk
(which the library also uses); 349 further historical associations are not
verified by that crosswalk alone and must not be presented as confirmed.

For locality matching there are 3,392 nonblank locality rows, of which 3,307
are comparable. The revised method returns 2,345 associations overall.
It improves agreement with the comparison code by 87 rows and reduces
disagreements by 132, at the cost of 45 more unresolved comparable rows.

For spatial matching, 18,941 rows have usable coordinate pairs; 18,934
lie within exactly one reference municipality polygon. The library agrees
with the separately calculated point-in-polygon for all 18,934 cases,
which checks implementation consistency, not independent coordinate accuracy.
Of 18,144 rows with coordinates and a polygon for the original declared
code, 1,584 are outside that polygon, 1,145 by more than 1 km and 459 by
more than 10 km. Administrative changes or source-coordinate errors may
explain discrepancies. Do not move coordinates automatically.

## Real regression examples

| Pharmacy ID | Original municipality | Original province | Declared code | Before | After | Code at coordinates |
|---|---|---|---|---|---|---|
| 14636 | PATERNO' | CT | 087033 | 076100 | 087033 | 087033 |
| 1307 | CALLIANO | AT | 005014 | 022035 | 005014 | 005014 |

The first case is Paternò (Catania), not Paterno (Potenza). The second
is the historic name of Calliano Monferrato (Asti), not Calliano (Trento).
The revised matcher correctly uses the province and historical names.
All 15 original name/OSM disagreements are resolved to the comparison
code; see [original record examples](assets/pharmacy-matching-regressions.csv).
The 37 previously concordant name/OSM rows that now remain unresolved
have outdated Sardinian province abbreviations (e.g. Carbonia/SU and
Olbia/SS). Current registry context is deliberately enforced instead of
silently ignoring it. The next improvement is dated historical context,
not unrestricted fuzzy matching.

## Interpretation and limitations

Agreement is not a manually adjudicated ground truth. The declared code
may itself be wrong; hence neither 100% agreement in this subset nor the
spatial comparison is proof of perfect accuracy. The crosswalk and
polygons are shared reference inputs. Frazione lookup is intrinsically more
ambiguous; OSM is incomplete and is not an authoritative locality registry.
The 91 remaining locality disagreements need review using additional
evidence. Fuzzy matching is intentionally excluded from this benchmark.
Results are evidence about this snapshot, not guarantees for other data.

## Reproduce

From the repository root, with the prepared 2026 data and locality index
already installed, activate the Python 3.12 environment. Obtain the exact
CSV above and store it outside the repository. No API credentials, PBF
download or ISTAT update is needed when the matching snapshot is present.

```powershell
python examples/benchmark_pharmacies/run_snapshot_benchmark.py --pharmacies "C:\percorso\farmacie_20261218.csv" --as-of 2026-12-18 --out benchmark_output/farmacie_2026
```

The runner reads the local data, makes no API calls and writes only
`summary.json`, `metrics.csv` and `rows.csv` to the chosen fresh output
directory. The previous and revised aggregate results are retained in
[before](assets/pharmacy-metrics-before.csv) and
[after](assets/pharmacy-metrics-after.csv); the detailed output is not
committed to the repository. The audit can also run with an external
ISTAT registry and shapefile using `benchmark_base.py --help`.

Reference checksums (for exact reproducibility, not installation requirements):

| Local file | SHA-256 |
|---|---|
| `df_comuni.pkl` | `edf059bca5c0b4017cd20a55d9fe5fb2dc891cab51567fd47de4e9438b67ad35` |
| `Anagrafica/anagrafica_istat.pkl` | `f4716408b737006b5666d2ac757e439afa50af0cdd282627b0784e306ab05eca` |
| `localities.csv` | `a5c0465bb464269403c129fb87ec07406c0518c6bc36b59175f6cb1a93b89f52` |
