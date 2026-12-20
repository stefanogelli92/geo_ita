# Historical administrative identifiers

Italian municipalities can change their ISTAT identifiers, denomination or province, or cease to exist following a merger. A historical identifier is not necessarily a data-entry error.

## Enrich a legacy customer registry (offline)

For an ISTAT 2026 reference snapshot:

```python
import pandas as pd
from geo_ita.data_enrichment import AddGeographicalInfo

df = pd.DataFrame({"customer_id": [1, 2, 3, 4, 5],
                   "municipality_code": ["092009", "090003", "048016",
                                         "048023", "999999"]})
matcher = AddGeographicalInfo(df)
matcher.set_comuni_tag("municipality_code")
matcher.run_simple_match()
result = matcher.get_result()
print(result[["municipality_code", "codice_comune", "denominazione_comune"]])
```

| Input | Current code | Current municipality |
|---|---|---|
| 092009 | 118006 | Cagliari |
| 090003 | 112001 | Alghero |
| 048016 | 048052 | Figline e Incisa Valdarno |
| 048023 | 048052 | Figline e Incisa Valdarno |
| 999999 | missing | unresolved |

The original column is retained. The example uses current codes as of the local
2026 snapshot; use six-digit strings if leading zeroes are needed in exported
codes. No API calls are required. If the original column already has the output
name `codice_comune`, use `get_result(suffix="_current")` to avoid overwriting it.

## Data-quality checks

```python
from geo_ita.data_enrichment import GeoDataQuality

quality = GeoDataQuality(df)
quality.set_comuni_tag("municipality_code")
quality.start_check()
warnings = quality.get_results()
print(warnings[["municipality_code", "denominazione_comune_check",
                "denominazione_comune_correction", "solved"]])
```

For a code-based input, the existing correction column contains the proposed
numeric code, not a municipality name. Current identifiers are not warnings.
Unknown identifiers remain warnings without a proposed correction. A
conflicting second geographical level may prevent a record from being fully solved.

## Sources and decision rules

The resolver reads only locally prepared files:

- `data_sources/Anagrafica/anagrafica_istat.pkl`: official previous/current
  municipality code crosswalk (where available, 2017–2025 classification).
- `data_sources/Variazioni/Variazioni amministrative e territoriali_dal 01.01.1991.pkl`:
  raw ISTAT administrative variations, including explicit source and destination
  codes. The previously processed variation table is a limited fallback.
- `data_sources/Anagrafica/ANPR_archivio_comuni.csv`: ANPR municipality archive
  (when present), with cadastral codes and validity dates.

Source references:
[ISTAT municipality registry](https://www.istat.it/storage/codici-unita-amministrative/Elenco-comuni-italiani.xlsx),
[ISTAT administrative variations](https://www.istat.it/storage/codici-unita-amministrative/Variazioni-amministrative-e-territoriali-dal-1991.zip),
[ANPR municipality archive](https://www.anagrafenazionale.interno.it/wp-content/uploads/ANPR_archivio_comuni.csv).

An identifier already present in the local reference always takes precedence.
For unmatched codes, the official previous-classification crosswalk takes
precedence over undated archive inference. Explicit code changes (AP) and
suppressions (ES), and contiguous ANPR periods of the same cadastral identity,
are followed to a current municipality. CD events contribute historical names;
partial boundary exchanges are not treated as successors. Multiple successors,
unknown branches, reused old identifiers without a dated crosswalk, and cycles
are not silently resolved.

Historical names use the same code-based evidence, normalized names and any
supplied province/region context; current matches take precedence. Context is
compared against the current registry, not historical province names. Optional
locality and similarity matching are separate from exact historical matching.

For extinct province codes the resolver only proposes a code when the ANPR
archive is present and all known member codes converge to the same current
province. A split province cannot be inferred from its old code alone. Region
codes use the current registry.

**Limitations:** the reference is the installed snapshot, not an arbitrary
historical date. This is not a reconstruction of past boundaries, nor a
redistribution of historical demographic counts. If a code was reused, the
input's vintage may be needed to distinguish historical identities. Prefer the
official crosswalk appropriate to the source date. Missing optional sources
reduce coverage. No claims are made about exhaustive historical coverage.

## Regression benchmark

The 2026 crosswalk contains 377 changed Sardinian municipality identifiers.
The integration test passes each old identifier through the ordinary public
matching API and checks the exact new identifier against ISTAT, preserving the
original rows. It is a regression test against a reference used by the library,
not an independent accuracy estimate or a test of arbitrary dirty customer data.

```bash
python -m pytest -q Test/unit/test_administrative_history.py Test/integration/test_administrative_history_real.py
```

## When both a name and a code are supplied

The 0.3.0rc3 joint quality check can disambiguate a reused identifier if the
exact historical name matches ANPR, the cadastral identity continues through
adjacent dated records to one current code, and the municipality match agrees.
The lookup by code alone still abstains on ambiguous reuse. For example,
092110 occurs for San Vero Milis and Escalaplano in different periods.
The pair Escalaplano and 092110 supports 118015 in the 2026 registry.

An abbreviation absent from the active registry can be replaced when a
historical code resolves uniquely and the supplied name matches the current
municipality after normalization. A conflicting point blocks that proposal.
