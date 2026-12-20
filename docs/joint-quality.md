# Geographic quality and municipality identification

Use the columns that matter for the analysis. A postal check is optional at
configuration time. Once enabled it contributes to the same issue count and
the same completion rule as every other configured field.

```python
import pandas as pd
from geo_ita.batch import check_quality

sites = pd.DataFrame({
    "city": ["Lecce", "Milano", "Lecce", "Leccee"],
    "istat": ["075035", "015146", "015146", "075035"],
    "zip": ["20121", "73100", "20121", "20121"],
})
audit = check_quality(sites, comune="city", codice_comune="istat", cap="zip")
print(audit[["city", "municipality_candidate", "municipality_status",
             "cap_check", "cap_correction", "quality_status"]])
```

With the bundled table, Lecce has a single CAP and Milano has many. For
the first row the name and ISTAT code agree on Lecce and the proposal is
73100. Milano retains a municipality candidate but the CAP needs review.
The third row contains two different municipality identities. The fourth
row has proposals for both the name and CAP. Original inputs stay intact.

## How to read the result

- `check` flags at least one issue, including missing configured values.
- `solved` means every flagged field has a proposal for that same field.
  No changes have been applied. Verify proposed changes before using them.
- `quality_status` is valid for no detected issues, proposed for complete
  proposals, partial for some proposals and review for issues without proposals.
- `municipality_candidate` is a numeric ISTAT identifier when available.
  Use six digits for display. It can coexist with a postal issue. Treat this
  column as a candidate, particularly for approximate or historical matches.
- `municipality_status` is unresolved, single, consistent or conflict.
  A conflict between identified municipalities clears the candidate.
  Counts use distinct input types (municipality field, separate ISTAT code
  and coordinates). Their underlying reference sources can overlap.
- `istat_status` distinguishes current, historical, missing, unknown or
  conflicting municipality codes. A replacement for an unknown code requires
  two agreeing municipality inputs. Historical and missing codes can use a
  single unopposed identification. Codes supplied as text retain leading zeros
  in proposals. An independent valid conflicting identifier requires review.
- `cap_status`, `cap_point_status` and `cap_code_status` record different
  comparisons. Use `cap_check` for their combined outcome. A CAP alone does
  not assign a municipality. Even a matching CAP cannot verify an address.

For a new postal proposal we require at least two agreeing municipality
inputs, no conflicting municipal identity and exactly one CAP in the active
national crosswalk. Missing, malformed and incompatible CAPs are eligible.
An unknown five-digit CAP is retained without raising an issue. Multiple CAPs, uncovered codes,
custom crosswalks and explicit postal polygons disable automatic CAP proposals.
When a conflict has no corroborating evidence, an unconfirmed city proposal
remains in cap_rejected_proposal. A flagged CAP without a proposal blocks solved.
Postal conflicts do not erase a city proposal supported by two agreeing
municipality sources unless the configured polygon test conflicts.

## Using the class API

```python
from geo_ita.data_enrichment import GeoDataQuality

q = GeoDataQuality(sites)
q.set_comuni_tag("city")
q.set_istat_tags(comune="istat")
q.set_cap_tag("zip")
q.start_check()
print(q.get_summary())
issues = q.get_results()
all_rows = q.get_results(all_rows=True)
```

Use set_istat_tags once for separate code columns. The optional provincia and
regione arguments take ISTAT code columns, and sigla takes the provincial
abbreviation alongside a separate provincial name. The batch equivalents are
codice_comune, codice_provincia, codice_regione and sigla. Additional province
and region identifiers validate a municipality candidate. They do not form
a stand-alone resolver of ambiguous municipalities.

Coordinates in longitude and latitude columns must be WGS84 decimal degrees.
When configured, missing or unusable coordinates remain issues. The checker
does not invent a point. For municipality names the class tries direct and
historical matching, local place lookup when installed and similarity on
eligible residual cases. The simple enrich function does not run this entire
sequence. No dedicated frazione field is needed.

## Reproduce the pharmacy case study

Use the [18 December 2026 CSV](https://www.dati.salute.gov.it/sites/default/files/opendata/FRM_FARMA_5_20261218.csv)
and the [same registry and local OSM index](benchmark-pharmacies.md) for comparable
results. Changing references or omitting the optional locality index can change results.
From the repository root with 0.3.0rc3 sources, run

```powershell
python -m examples.benchmark_pharmacies.quality "$HOME\Downloads\FRM_FARMA_5_20261218.csv" --out benchmark_output/quality
```

The four CSVs use row_id to retain repeated pharmacy IDs. Compare without_cap.csv
and with_cap.csv on this key. Only complete proposals are applied to a temporary
copy. Read passed_recheck only for those rows. The original source stays intact.

Of 5,182 flagged rows, 1,636 passed after proposals and 3,546 need review,
including 203 with partial proposals. CAP contributed 842 flags and 754
proposed values. These counts overlap with other fields.

The open rows break down into four exclusive groups, in the order below.

- 1,850 have missing coordinates (1,843) or a point without an identified municipality (7).
- 1,654 have conflicting municipality evidence. For pharmacy 2, the name
  and code identify Torino and CAP 10123 fits Torino. The point falls in
  Beinasco. The row stays open and cap_point_status shows the conflict.
- 33 have only a CAP issue outstanding.
- 9 have other open administrative issues.

A compatible CAP never guarantees delivery at a specific address. Without a
decisive polygon result, a CAP consistent with one of several conflicting
municipalities does not itself need correction. Missing or malformed CAP
values remain completeness or format issues when the column is enabled.

For municipality-level analysis, no_points.csv includes municipality, province
abbreviation, region, ISTAT municipality code and CAP. Of 20,784 rows, 2,033
were flagged, 1,931 passed after proposals and 102 need review. Removing
coordinates also removes independent evidence of geographic conflicts.

## Investigate a point that disagrees with a record

When configured, missing coordinates keep a row open even when the name,
code and CAP agree. Use `coordinates_check` for missing or unassigned points.
Use `coordinates_conflict` to find points in a different municipality from
an identified name or code. Inspect `point_municipality_code` and
`name_code_agree` alongside the original fields. Agreement can include
historical codes resolved with the help of the name. These are not always
independent votes. The checker never replaces the location with a centroid.

In the full run, 1,633 of the 1,654 conflicts have a matched name and code
that agree with each other. Pharmacy 2 is one example. The other 21 require
additional evidence. The overall count of open rows stays unchanged from rc2.

In the run without coordinates, the 88 open Sardinian rows in rc2 fell to
13. All 75 additional proposals passed a second consistency check. They
include the historical code 092110 for Escalaplano and the retired province
abbreviation SU for Guspini. This is a consistency check against the same
snapshot. It cannot independently verify a store's location.
