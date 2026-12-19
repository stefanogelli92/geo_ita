# Exploratory postal code audit

The [Garda Informatica archive](https://www.gardainformatica.it/database-comuni-italiani)
dated 18 December 2026 was compared with the local ISTAT reference of
1 January 2026 and the [pharmacy benchmark](benchmark-pharmacies.md).
The source is an independent database, not an official Poste Italiane registry.
The source archive is not redistributed. The audit preserves leading zeroes
and accepts multiple municipalities per CAP and multiple CAPs per municipality.

| Registry comparison | Count |
|---|---:|
| CAP–municipality pairs | 8,458 |
| Malformed rows or exact duplicates | 0 |
| Matched ISTAT identifiers | 7,893 of 7,896 |
| Municipalities in the reference with multiple CAPs | 42 |
| Distinct CAPs | 4,671 |
| CAPs linked to one code | 4,121 |
| CAPs shared by multiple codes | 550 |

The January reference contains Lirio (018082), Castegnero (024027)
and Nanto (024071), absent as separate codes in the CAP table. The Garda
data includes Castegnero Nanto (024129), absent in the January reference.
Check administrative dates before interpreting mismatches as defects.

## Pharmacy comparison

The 20,383 comparable rows include 14,415 matches to an unambiguous CAP,
4,650 matches to a shared CAP, 762 incompatible pairs and 556 CAPs absent
from the table. The remaining 401 active rows have no comparison code.

For 99 rows unresolved by name + province + OSM, a unique CAP agrees with
the comparison code in 61 cases and disagrees in **one**. A shared CAP
contains the expected code in 27 cases. Six other shared CAPs exclude it
and four CAPs are absent. An automatic CAP-only fallback would therefore
introduce a disagreement even on this small subset.

For the 91 locality disagreements, the CAP supports only the reference in
63 rows, only the locality prediction in 9, both in 8 and neither in 7.
Four CAPs are absent. Here “only” refers to the two competing codes, not
to a globally unique CAP.

Use this evidence to prioritize manual review. The declared code and CAP
can originate in the same source. The audit does not change library
predictions, local reference files or benchmark labels.

## Reproduce

Run the pharmacy benchmark first. Then, from the project root:

```powershell
python -m examples.benchmark_pharmacies.audit_cap --archive "C:\data\garda.zip" --pharmacies "C:\data\farmacie_20261218.csv" --rows benchmark_output/farmacie_2026/rows.csv
```

Use the [original archive](https://www.gardainformatica.it/gi_db_comuni/gi_db_comuni-2026-12-18-49b5e.zip)
and the same pharmacy CSV. [Results and input checksums](assets/pharmacy-cap-audit.json)
identify the exact source files. The script makes no network requests.
