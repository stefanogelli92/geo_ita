# geo_ita

Python toolkit for Italian geographical data enrichment, quality checks and spatial analysis.

The library combines official administrative data with methods for resolving inconsistent
location names, checking geographic hierarchies, enriching tabular datasets and visualising
territorial information.

![Tests](https://github.com/stefanogelli92/geo_ita/actions/workflows/tests.yml/badge.svg?branch=dev)

## Capabilities

| Module | What it provides |
| --- | --- |
| `geo_ita.data` | Municipalities, provinces, regions, boundaries, demographics and data updates |
| `geo_ita.data_enrichment` | Geographic matching, geocoding, reverse geocoding, distance-based grouping, population estimates and data quality |
| `geo_ita.plot` | Static and interactive choropleth maps and point maps |

## Installation and data

The project is maintained on the `dev` branch. Python 3.10 or 3.11 is recommended for the current dependency set. A clean, independently verified
package release is not yet available. For development, clone the repository and install
its dependencies in a dedicated environment:

```bash
git clone --branch dev https://github.com/stefanogelli92/geo_ita.git
cd geo_ita
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run examples from the repository root. The current source expects prepared data under
`geo_ita/data_sources/`; these files are not tracked in Git. Keep your existing trusted
local data directory. A fresh clone alone is not sufficient for dataset-dependent examples. The local maintenance archive includes the recovered prepared 2024-era snapshot (7,899 municipalities, 107 provinces, 20 regions). It is not a new official data release.
The legacy `update_data_istat()` function can refresh local data but is not yet verified
as a complete fresh-install bootstrap. Do not run it over your only copy of the datasets.

Locality matching can use an optional offline index built from OpenStreetMap place
nodes and the local ISTAT municipality boundaries. See [locality setup](docs/localities.md).
No Google API or Google scraping is used. Web-assisted matching is optional and disabled
unless `GEO_ITA_BRAVE_API_KEY` is configured. Nominatim geocoding still uses an external
service; respect its usage policy and avoid sending sensitive addresses without authorization.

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
```

The matching workflow supports official codes, bilingual names, administrative changes,
offline locality lookup, optional web-assisted searches and explicit manual corrections.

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
warnings = quality.get_results()
print(warnings)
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

Groups are connected components: two points can belong to the same group through a chain
of neighbours. The current implementation uses Web Mercator; distances are approximate
and affected by latitude.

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

The previous README and package metadata declared different licenses (MIT and GPLv3).
The project owner must resolve this discrepancy before a new public distribution.
Third-party datasets may have separate terms.
