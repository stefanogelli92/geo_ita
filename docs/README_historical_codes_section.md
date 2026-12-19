### Update legacy municipality identifiers

Customer registries can contain former ISTAT codes after administrative
reorganizations or municipal mergers. `geo_ita` can reconcile these identifiers
against the installed current reference, without a network request or fuzzy
matching of numeric codes.

```python
import pandas as pd
from geo_ita.data_enrichment import AddGeographicalInfo

df = pd.DataFrame({"municipality_code": ["092009", "048016", "048023"]})
matcher = AddGeographicalInfo(df)
matcher.set_comuni_tag("municipality_code")
matcher.run_simple_match()
print(matcher.get_result()[["municipality_code", "codice_comune", "denominazione_comune"]])
```

With the 2026 reference, Cagliari's previous code resolves to `118006` and both
former municipalities of Figline Valdarno and Incisa in Val d'Arno resolve to
`048052`. A regression test verifies all 377 official Sardinian code changes.
Ambiguous and unknown successors are left unresolved rather than guessed.

See [historical administrative identifiers](docs/administrative-history.md)
for data-quality checks, source information and limitations.
