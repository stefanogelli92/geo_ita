# geo_ita

Match Italian municipalities in customer, supplier and site records. Check
whether municipality, province and region agree, enrich rows with official
data and keep uncertain matches available for review.

**Python 3.11–3.12 · Offline ISTAT reference · MIT software license**

```python
import pandas as pd
from geo_ita.data_enrichment import AddGeographicalInfo

sites = pd.DataFrame({"city": ["Prato", "Milano", "Milano"],
                      "province": ["PO", "MI", "RM"]})
matcher = AddGeographicalInfo(sites)
matcher.set_comuni_tag("city")
matcher.set_province_tag("province")
matcher.run_simple_match()
result = matcher.get_result(include_diagnostics=True)
print(result[["city", "province", "codice_comune", "match_status"]])
```

Prato (PO) and Milano (MI) match. Milano (RM) stays unresolved. Duplicate
customer rows keep their original order and index. Diagnostics are opt-in.

[Install](#installation-and-data) · [API](docs/api.md) · [Examples](#quick-examples)

## Customer data quality with pandas or Polars

**Which records need a second look?** A shared postal code can agree with
several municipalities. A conflicting CAP can also make an otherwise plausible
spelling correction unsafe. Keep the original value and review the evidence.

```python
from geo_ita.batch import check_quality

customers = pd.DataFrame({"city": ["Pratoo", "Pratoo"], "zip": ["59100", "20121"]})
audit = check_quality(customers, comune="city", cap="zip")
print(audit[["city", "zip", "cap_status", "cap_veto", "solved"]])
```

The first row retains a proposal for Prato. The second keeps it in
`cap_rejected_proposal` for review. The offline Garda Informatica table
covers 7,893 of 7,896 municipalities in the included ISTAT snapshot. A shared
CAP can support multiple candidates. A conflict calls for review.

Filter on `check` to see issues. `solved` means a proposal covers each issue.
A valid row has both flags set to False. Original values remain unchanged.

Pass a Polars DataFrame to the same functions with the optional `polars`
extra. [Batch matching, CAP sources and coordinates](docs/postal-batch.md).

## Matching performance

With a million synthetic customer rows and repeated municipality names,
median batch times on a Windows machine were **1.57 s with pandas** and
**1.11 s with Polars**. On Linux they were **1.48 s** and **1.15 s**.
Three warm runs per engine, excluding data generation. Key diversity and
hardware affect the result. Run `python -m examples.benchmark_batch` to compare.

### Earlier pandas benchmark

A synthetic batch of **1 million rows** with repeated names and provinces took
**1.73 s** in 0.1.0 versus 3.11 s in 0.1.0rc2. Median of three Linux runs with
Python 3.12, including the local registry read. The separate pharmacy comparison
returned identical records and diagnostics across versions.
[Workloads, limitations and measurements](docs/matching-performance.md).

## Capabilities

| Module | What it provides |
| --- | --- |
| `geo_ita.data` | Municipalities, provinces, regions, boundaries, demographics and data updates |
| `geo_ita.data_enrichment` | Geographic matching, geocoding, reverse geocoding, distance-based grouping, population estimates and data quality |
| `geo_ita.plot` | Static and interactive choropleth maps and point maps |

## Real-world benchmark: geographic data quality

Can a customer or site registry be linked to the correct Italian municipality
when names, administrative codes and localities are inconsistent or outdated?

To evaluate this workflow on real data, we use the open **Italian pharmacy
registry** published by the Ministry of Health: 20,784 active records on
18 December 2026, compared with the local ISTAT 2026 registry and an offline
OpenStreetMap locality index. This is a reproducible proxy for enterprise data,
not a claim that the public dataset can be cleaned automatically.

| Matching input | Comparable records | Agreement | Disagreement | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| Normalized name + province (baseline) | 20,383 | 20,222 | 0 | 161 |
| Municipality + province, before fix | 20,383 | 20,306 | 15 | 62 |
| Municipality + province, geo_ita | 20,383 | 20,284 | 0 | 99 |
| Locality + province, before fix | 3,307 | 2,112 | 223 | 972 |
| Locality + province, geo_ita | 3,307 | 2,199 | 91 | 1,017 |

The geo_ita rows include offline locality matching. For name matching, all 15
previous disagreements were removed, including **Paternò (CT)** and
**Calliano Monferrato (AT)**. The stricter method intentionally leaves some
records with outdated province information unresolved. Historical code matching
also reconciled all 464 records with an official previous/current code
crosswalk. The crosswalk is shared with the resolver, so this is not an
independent accuracy test.

Agreement means consistency with the declared municipality code (or its known
official successor); it does not prove that the declared value is correct.
Unresolved records and disagreements require review.

[Benchmark methodology, real record examples and reproduction instructions](docs/benchmark-pharmacies.md).

[Exploratory postal code audit](docs/cap-audit.md) compares a separate CAP source with the registry. CAP does not affect the results above.

## Installation and data

### Installing the data wheel

With Python 3.11 or 3.12, open a directory outside the source checkout and
install the downloaded wheel:

```bash
python -m pip install geo_ita-0.2.0-py3-none-any.whl
python -c "from geo_ita.data import get_df_comuni; print(len(get_df_comuni()))"
```

The wheel contains the 1 January 2026 ISTAT reference. The first call
prepares local files offline, then returns 7,896 municipalities on a fresh
installation. Existing local references take priority. Use
`python -m geo_ita.update_istat --check` to inspect yours or
`python -m geo_ita.update_istat` to refresh it. The optional OSM index and HDX
population grid are separate. Run `python -m geo_ita.update_istat --with-cap`
to refresh ISTAT and CAP, or `python -m geo_ita.update_istat --cap-only` for
just the postal table. Add `--check` for offline validation. See [packaging and data locations](docs/distribution.md).

Static online map backgrounds require the `basemap` extra. Experimental
density tools use the `density` extra. Standard map imports, matching and
offline quality checks work with the base installation.

### Developing from source

The development branch contains the source code. Install its requirements
from a checkout and prepare the local snapshot as described below.

```bash
git clone --branch dev https://github.com/stefanogelli92/geo_ita.git
cd geo_ita
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Prepare or verify the local ISTAT data

From the repository root, run `python -m tools.update_istat --check` to validate
an existing snapshot offline. On a fresh checkout, download the core registry,
population, administrative changes and boundaries with:

```bash
python -m tools.update_istat
```

On Windows you can also double-click `update_istat.cmd`. The update checks
the current year and can retry the previous year as a whole if a dated source
is unavailable. A successful update replaces the active reference and keeps
a local backup. Use `--dry-run` to preview without installing. See the
[update guide](docs/istat-update.md) for limitations, historical years and
recovery. The benchmark uses the 1 January 2026 reference.

Locality matching can use an optional offline index built from OpenStreetMap place
nodes and the local ISTAT municipality boundaries. See [locality setup](docs/localities.md).
Matching, quality checks and map backgrounds run offline by default with
prepared data. No Google API is used. Online locality lookup requires
explicit opt-in. Address geocoding, reverse geocoding, explicit web searches
and data downloads still use external services. See [offline settings and
diagnostics](docs/quality-offline.md) before processing confidential data.

## Quick examples

### Retrieve official geographic information

```python
from geo_ita.data import get_df_comuni

municipalities = get_df_comuni()
print(municipalities[["denominazione_comune", "denominazione_regione", "popolazione"]].head())
```

### Resolve inconsistent municipality names

```python
import pandas as pd
from geo_ita.data_enrichment import AddGeographicalInfo

df = pd.DataFrame({"city": ["Milano", "Florence", "Porretta Terme"]})
matcher = AddGeographicalInfo(df)
matcher.set_comuni_tag("city")
matcher.run_simple_match()
# matcher.run_find_frazioni_local()  # after building the optional locality index
matcher.run_similarity_match()
print(matcher.get_similarity_result())  # Review before accepting
# matcher.accept_similarity_result()
result = matcher.get_result()
# Optional: matcher.get_result(include_diagnostics=True)
```

The matching workflow supports official codes, bilingual names, administrative changes,
offline locality lookup, optional web-assisted searches and explicit manual corrections.
When province and region are supplied, both constrain the candidate search.
Ambiguous identities are not guessed. See [historical administrative identifiers](docs/administrative-history.md)
for changing ISTAT codes.

### Detect geographic inconsistencies

```python
import pandas as pd
from geo_ita.data_enrichment import GeoDataQuality

df = pd.DataFrame({
    "city": ["Firenze", "Milano"],
    "province": ["FI", "RM"],
    "region": ["Toscana", "Lombardia"],
})
quality = GeoDataQuality(df)
quality.set_comuni_tag("city")
quality.set_province_tag("province")
quality.set_regioni_tag("region")
quality.start_check()
warnings = quality.get_results()  # one row per flagged input record
print(quality.get_summary())
print(quality.get_results(distinct=True))  # includes affected_rows
# quality.plot_result()
```

![Geographic data quality example](Test/usage_geo_data_quality.PNG)

### Group nearby points

```python
import pandas as pd
from geo_ita.data_enrichment import aggregate_point_by_distance

points = pd.DataFrame({
    "latitude": [45.46, 45.4601, 45.50],
    "longitude": [9.19, 9.1901, 9.25],
})
result = aggregate_point_by_distance(points, 100,
                                     latitude_column="latitude",
                                     longitude_column="longitude")
```

Groups are connected components. A chain of neighbours can link points farther
apart than the threshold. Both grouping and `get_population_nearby` measure
inclusive distances on the WGS84 ellipsoid. For projected x/y columns, pass
`input_crs` explicitly. Invalid coordinates receive a missing result.

[Distance benchmark](docs/distance-benchmark.md) · 18,941 pharmacy locations,
500 m groups and population estimates using the HDX 2020 grid.

### Visualise geographic data

```python
from geo_ita.data import get_df_regioni
from geo_ita.plot import plot_choropleth_map_regionale

plot_choropleth_map_regionale(
    get_df_regioni(), regione_column="denominazione_regione", color_column="popolazione"
)
```

![Regional choropleth](Test/usage_choropleth_regionale.png)

## Data provenance and limitations

Administrative boundaries, registry information and demographics are derived from ISTAT.
High-resolution population estimates use the dataset described by
[Humanitarian Data Exchange](https://data.humdata.org/dataset/italy-high-resolution-population-density-maps-demographic-estimates).
Data vintage depends on the local files and update history; the library does not guarantee
that a local snapshot reflects current administrative boundaries or population.

Matching suggestions require review. Population estimates are not census counts.
External geocoding is subject to coverage, rate limits and provider availability.

## Development

See the [public API reference](docs/api.md) and [testing instructions](docs/testing.md). The offline tests live in `Test/unit/`; existing data-dependent and external-service tests remain in `Test/`.

## License

The software is distributed under the [MIT License](LICENSE).
The packaged ISTAT data and the Ministry of the Interior's ANPR historical
municipality data are attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The Garda Informatica CAP table is distributed under MIT.
See [sources and transformations](docs/DATA_SOURCES.txt).
