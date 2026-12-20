# Checking business records by municipality, postal code and location

## Run offline

By default, the library reads the bundled 18 December 2026 table from the [Garda Informatica](https://www.gardainformatica.it/database-comuni-italiani)
ZIP directly, or provide a dated crosswalk from your organization. Record the source
and date with the output. An independently maintained crosswalk can lag or precede
the installed municipality registry. The library never sends customer data to Garda.

```python
import polars as pl
from geo_ita.batch import check_quality, enrich
from geo_ita.postal import PostalIndex

ref = PostalIndex()
customers = pl.DataFrame({"id": [1, 2, 3], "city": ["Pratoo", "Pratoo", "Roma"],
                          "zip": ["59100", "20121", "00184"]})
audit = check_quality(customers, comune="city", cap="zip", reference=ref)
print(audit.filter(pl.col("check")).select(
    "id", "zip", "cap_status", "denominazione_comune_correction",
    "cap_rejected_proposal", "solved"))
matched = enrich(customers, comune="city", diagnostics=True)
```

With a pandas DataFrame, use the same functions, then filter with
`audit.loc[audit["check"]]`. Existing class methods remain available for pandas.

```python
from geo_ita.data_enrichment import GeoDataQuality

q = GeoDataQuality(customers_pd)
q.set_comuni_tag("city")
q.set_cap_tag("zip", ref)
q.start_check()
print(q.get_summary())
issues = q.get_results()
all_rows = q.get_results(all_rows=True)
groups = q.get_results(distinct=True)
```

Read CAP as strings, including leading zeroes. A reference can be a pandas
DataFrame, a comma or semicolon CSV with columns `cap` and `codice_comune`
(or `codice_istat`), a Garda ZIP containing `csv/gi_cap.csv`, or a reusable
PostalIndex. For a Polars crosswalk, pass its two columns as
`pd.DataFrame(pairs.to_dict(as_series=False))` to PostalIndex. Duplicate pairs collapse.
Malformed reference rows stop loading. Omit reference to use the active offline table. Pass reference=False to check
format only. Omitting the CAP column disables postal checks.
A five-digit integer is accepted. A four-digit value is never silently padded.

## Reading the evidence

| Field or value | Interpretation |
|---|---|
| cap_status | Evidence for the municipality matched or proposed by geo_ita. Without a municipality column, use the municipality determined from the point when available. |
| compatible / compatible_shared | Pair found, with one or several possible municipalities for this CAP. Address accuracy remains unknown. |
| conflict | Both codes occur in the reference, but this pair is absent. Review both values and their dates. |
| missing / malformed | Empty or invalid format. |
| unknown_cap / uncovered_code | Insufficient reference coverage. Informational only. |
| no_match / format_only | No municipality candidate or no crosswalk. Neither proves compatibility. |
| cap_check | Combined postal issue. A row requires a CAP proposal to be fully covered when this is true. |
| cap_veto | A conflict suppressed a proposed municipality correction. Inspect cap_rejected_proposal. Other geographic proposals remain visible. |
| solved | The quality rules have proposals covering the detected issues. No input has been corrected automatically. |

A shared CAP never resolves a homonym by itself. A missing CAP can leave a proposal visible with solved false.
Unknown CAPs, uncovered municipalities, ambiguous polygons and invalid points
do not by themselves raise a postal issue or veto proposed changes. When
municipalities disagree, compatibility with one of them leaves the geographic
conflict open without blaming the CAP. A definite polygon conflict still counts. Filter by solved before using
suggestions. Format-only success says nothing about whether a CAP exists.

## Coordinates

Pass longitude and latitude in WGS84 decimal degrees. For example,
`check_quality(df, cap="zip", reference=ref, longitude="lon", latitude="lat")`
checks whether the point's ISTAT municipality accepts the CAP (cap_point_status).
Within a multi-CAP city this cannot locate a specific delivery area.

Add `boundaries="zones.gpkg"` or a GeoDataFrame of valid polygons with CRS and
a string column named cap for a separate cap_zone_status. The class API uses
`q.set_latitude_longitude_tag("lon", "lat")` and `q.set_cap_tag("zip", ref, boundaries=zones)`.
Poste Italiane offers [CAP Zone](https://business.poste.it/professionisti-imprese/prodotti/cap-zone-dati-integrabili-in-sistemi-geografici-gis.html).
Supply appropriately licensed data and rename the postal column if needed.
Edges and overlapping different CAPs are ambiguous. A point outside the supplied
coverage is unverified and alone does not trigger a conflict. Invalid points
require review. Tests use synthetic polygons, including reprojection.

## Engine and cost

Install the optional polars extra. Pass an eager DataFrame. For LazyFrame, filter
and select the columns needed before calling collect. The batch API preserves
the input engine and row order. Polars handles distinct keys and a many-to-one
left join including null keys. Only distinct geographic combinations enter the
pandas matching engine. The base package still requires pandas and GeoPandas.
Rename colliding output fields or use suffix for enrichment. Simple enrichment
expects a nonempty frame. The quality API includes offline proposal generation.

Run `python -m examples.benchmark_batch` for one million synthetic rows cycling
through ISTAT municipalities, with unknown names and missing values. Median of
three warm Linux runs after one warm-up per engine, Python 3.12, Polars 2.2.0,
four Polars threads, 1.48 s pandas and 1.15 s Polars. The script checks IDs and
municipality code equality. Timings exclude input construction and file IO.
For mostly distinct keys, conversion and joining can dominate. There is no
automatic row-count threshold.

## Calibration with pharmacies

Repeat the [postal audit](cap-audit.md) replacing the audit_cap module with
`examples.benchmark_pharmacies.postal_review` and keeping the same arguments.
The 20,383 comparable records yielded identical statuses in pandas and Polars.
The original audit counted two uncovered codes among incompatible pairs and one
malformed CAP among unknowns. The current review keeps those categories separate.

| Compared with the benchmark | Compatible | Shared | Conflict | Malformed | Uncovered | Unknown |
|---|---:|---:|---:|---:|---:|---:|
| Comparison code | 14,415 | 4,650 | 760 | 1 | 2 | 555 |
| Locality prediction agrees | 1,396 | 398 | 230 | 1 | 0 | 174 |
| Locality prediction disagrees | 7 | 10 | 69 | 0 | 1 | 4 |

These are comparisons of existing predictions, not independently verified
address labels. Of 299 conflicting locality predictions, 230 agree with the
benchmark code. Keep the original value and review the evidence.

See [joint quality checks](joint-quality.md) for municipality candidates, partial proposals and CAP corrections.
