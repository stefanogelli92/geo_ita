# Quality checks, offline defaults and matching diagnostics

## Count affected records

```python
import pandas as pd
from geo_ita.data_enrichment import GeoDataQuality, AddGeographicalInfo

df = pd.DataFrame({"id": [1, 2, 3], "city": ["Prato", "Milano", "Milano"],
                   "province": ["PO", "RM", "RM"]})
q = GeoDataQuality(df)
q.set_unique_key_column("id")  # optional, must be unique
q.set_comuni_tag("city")
q.set_province_tag("province")
q.start_check()
print(q.get_summary())
print(q.get_results())               # flagged IDs 2 and 3
print(q.get_results(distinct=True))  # one flagged combination, affected_rows = 2
q.plot_result(distinct=True, save_in_path="quality.html")
```

A check runs once per combination of configured geographic values. The optional
identifier is excluded from grouping. By default get_results() expands only
flagged rows, preserving their source index and order even when indices repeat.
It returns the configured geographic fields, optional ID and check outputs.
Use distinct=True to inspect one row per flagged combination without record IDs.
Existing users who counted combinations should switch to this option.

get_summary() provides rows and distinct counts over **all** inputs. Each
includes total, valid, issues, issue_rate (0–1), with_proposal and unresolved.
The legacy solved flag means that every flagged field has a proposal.
Review these proposals before updating any source system. The HTML report
shows flagged records only. Use distinct=True for large datasets. No report
is written when no rows are flagged.

## Inspect individual matches

```python
m = AddGeographicalInfo(df)
m.set_comuni_tag("city")
m.set_province_tag("province")
m.run_simple_match()
m.run_find_frazioni()
plain = m.get_result()
explained = m.get_result(include_diagnostics=True)
```

The original method signature remains usable. Diagnostics are generated on
request. The matcher retains sparse provenance for non-direct decisions on
distinct inputs. A suffix such as suffix="_geo" also applies to the four
diagnostic fields. A collision requires a different suffix.

| Field | Interpretation |
|---|---|
| match_status | matched, missing, ambiguous, unresolved, or registry_only for extra registry rows from an outer join |
| match_method | exact, normalized, alias, code, abbreviation, historical_code, historical_name, simplified_name, locality, fuzzy, manual, nominatim or web |
| match_score | String similarity for an accepted fuzzy result only. It is not a probability. |
| match_reason | Missing input, multiple candidates or localities, uncertain history, conflicting or unknown context, or no match |

The reported method is the final successful stage. A normalized or exact name
may also have required province and region filtering. Unaccepted similarity
proposals remain visible separately through get_similarity_result().

## When does data leave the machine?

Prepared data is required. Standard quality checks, municipality lookup and
locality matching use local data by default. These calls enable online lookups:

- m.run_find_frazioni(allow_external_services=True) permits Nominatim.
- get_geo_info_from_comune(..., allow_external_services=True) permits the same fallback.
- q.start_check(allow_external_services=True) additionally permits configured Brave
  web search. The key alone does not start online quality checks.
- run_find_frazioni_on_web() explicitly requests Brave search when configured.
- Address and reverse geocoding are external operations. Updates download source files.
- add_map_background=True requests online tiles on point maps and quality maps.
  The default uses local outlines. Exported HTML can contain source data.

Previously run_find_frazioni() could contact Nominatim implicitly. Callers
that need that behavior must explicitly opt in. Avoid public geocoding
services for bulk lookups or confidential inputs.
