# Offline locality matching

The index maps named OpenStreetMap places (including hamlets, villages, suburbs and
localities) to ISTAT municipality codes by point-in-polygon spatial join. It is not
an official or exhaustive list of Italian frazioni.

## Build the index once

Keep the existing `geo_ita/data_sources/` directory. The builder uses the municipality
geometries stored in `df_comuni.pkl` (using the configured ISTAT shape CRS) unless you provide another vector file.

1. Download the Italy `.osm.pbf` extract from [Geofabrik](https://download.geofabrik.de/europe/italy.html).
   This is a large file; store it outside the repository.
2. Install the optional dependencies:
   ```bash
   python -m pip install -r requirements-localities.txt
   ```
3. From the repository root, run:
   ```bash
   python -m tools.build_localities --pbf "PATH/italy-latest.osm.pbf"
   ```
   Alternatively, if you have a point GeoJSON or GeoPackage with a `name` column:
   ```bash
   python -m tools.build_localities --points "PATH/places.geojson" --boundaries "PATH/municipalities.gpkg"
   ```
   The boundaries must contain `codice_comune` (or use `--code-column`) and a declared CRS.

Output: `geo_ita/data_sources/localities.csv` and `localities.metadata.json`.
Set `GEO_ITA_LOCALITIES_PATH` to use a different file, or pass `path=` to the local lookup.
Keep the index aligned with the version of the ISTAT registry and rebuild it when
administrative boundaries change. The builder does not download data or overwrite the
ISTAT datasets. It does replace the generated index when rerun.

The PBF importer reads **named place nodes only**, not place ways or relations. It uses
`name`, `name:it`, `alt_name`, `loc_name` and `official_name`. Points on borders or in
overlapping municipalities are not assigned. The CSV retains source OSM node IDs.
The [pharmacy benchmark](benchmark-pharmacies.md) reports results for one national index.

## Use it

```python
from geo_ita.data_enrichment import AddGeographicalInfo

matcher = AddGeographicalInfo(df)
matcher.set_comuni_tag("city")
matcher.set_province_tag("province")  # optional, but useful for homonyms
matcher.run_simple_match()
matcher.run_find_frazioni_local()
print(matcher.get_not_matched_list())
result = matcher.get_result()
```

Only unresolved municipality names are processed. Aliases matching multiple municipality
codes remain unresolved unless the provided province/region uniquely identifies a
candidate. Conflicting context and unknown/stale municipality codes are not guessed.
The lookup resolves to a unique current registry identifier. It cannot
override an ambiguity between official municipality candidates. A locality
with the same name as a municipality in another province can be resolved
only if the locality index and supplied context identify one candidate.
Context refers to the current registry; outdated province abbreviations may
therefore leave a record unresolved.

By default `run_find_frazioni()` uses the index if present and otherwise
leaves records unmatched. To explicitly permit Nominatim after local lookup,
use `run_find_frazioni(allow_external_services=True)`. The dedicated
`run_find_frazioni_local(path)` requires the index file. Data quality
has its own opt-in. See [offline defaults](quality-offline.md).

## Optional web search

The previous Google API and scraping implementation has been removed. The existing
`run_find_frazioni_on_web()` and address-recovery code now use Brave Search if the
environment variable `GEO_ITA_BRAVE_API_KEY` is configured. Without it, web search is
skipped. A provider failure leaves values unresolved. Brave may require a paid plan;
check current provider terms. Web search can send locality names or addresses to an
external service, so only enable it for appropriate data.

Nominatim is separate and remains available; observe its
[usage policy](https://operations.osmfoundation.org/policies/nominatim/).
Do not use the public endpoint for large-scale batch geocoding.

## Data licensing

OpenStreetMap data: © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright).
ISTAT boundaries: retain the source, date and applicable attribution/licensing information.
The generated index is derived data; review ODbL and ISTAT terms before redistributing it.
The builder's metadata is a starting point, not a complete license or provenance audit.
