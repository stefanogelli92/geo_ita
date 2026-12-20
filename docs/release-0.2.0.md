# geo_ita 0.2.0

Check customer locations with pandas or Polars and review inconsistent postal codes offline.

The package includes the January 2026 ISTAT snapshot and 8,458 CAP–municipality
pairs from Garda Informatica, dated 18 December 2026. The postal table covers
7,893 of the 7,896 municipalities in this snapshot. Review administrative dates
when a code is missing. A conflicting CAP can block a suggested municipality
correction. The original input and blocked proposal remain available.

Install with Python 3.11 or 3.12. After publication, use
`python -m pip install "geo-ita[polars]==0.2.0"` for Polars support or
`python -m pip install geo-ita==0.2.0` for the base package.

```python
import pandas as pd
from geo_ita.batch import check_quality

customers = pd.DataFrame({"city": ["Leccee", "Roma"], "zip": ["20121", "00184"]})
result = check_quality(customers, comune="city", cap="zip")
print(result.loc[result["check"], ["city", "zip", "cap_status", "cap_rejected_proposal"]])
```

The check flag identifies rows to review. A solved row has proposals covering all issues.
Use check=False to identify rows that passed. A CAP by itself cannot verify a street
address. Postal polygons require a separate source. The package retains five invalid
municipal geometries from ISTAT and the administrative changes archive ends in 2024.
