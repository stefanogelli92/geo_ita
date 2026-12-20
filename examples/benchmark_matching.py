"""Measure end-to-end enrichment of synthetic customer records. Run one case per process."""
import argparse
import hashlib
import json
import logging
import sys
import time

import numpy as np
import pandas as pd
from geo_ita.data import get_df_comuni
from geo_ita.data_enrichment import AddGeographicalInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["repeat", "distinct", "pharmacies"])
    parser.add_argument("--csv", help="Ministry of Health pharmacy CSV for 2026-12-18")
    parser.add_argument("--save", help="Save distinct results for comparison")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    if args.case == "pharmacies":
        raw = pd.read_csv(args.csv, sep=";", dtype=str, keep_default_na=False)
        start = pd.to_datetime(raw.data_inizio_validita, format="%d/%m/%Y", errors="coerce")
        end = pd.to_datetime(raw.data_fine_validita, format="%d/%m/%Y", errors="coerce")
        active = (start <= "2026-12-18") & (raw.data_fine_validita.eq("-") | (end >= "2026-12-18"))
        frame = raw.loc[active, ["cod_farmacia", "comune", "sigla_provincia"]].copy()
        frame.columns = ["id", "city", "prov"]
    else:
        registry = get_df_comuni()[["denominazione_comune", "sigla"]]
        n = 1_000_000 if args.case == "repeat" else 50_000
        frame = registry.iloc[np.arange(n) % len(registry)].reset_index(drop=True)
        frame.columns = ["city", "prov"]
        frame["id"] = np.arange(n)
        if args.case == "distinct":
            frame["city"] = "Unknown_" + frame.id.astype(str)
        else:
            frame.loc[::100, "city"] = "Unknown"
            frame.loc[::137, "city"] = None
    t0 = time.perf_counter()
    m = AddGeographicalInfo(frame)
    m.set_comuni_tag("city")
    m.set_province_tag("prov")
    m.run_simple_match()
    t1 = time.perf_counter()
    result = m.get_result(include_diagnostics=args.case == "pharmacies")
    t2 = time.perf_counter()
    if sys.platform.startswith("linux"):
        import resource
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    else:
        rss = None
    assert result.index.equals(frame.index) and result.id.equals(frame.id)
    digest = hashlib.sha256(pd.util.hash_pandas_object(result).values.tobytes()).hexdigest()
    if args.save:
        result.to_csv(args.save, index=True)
    print(json.dumps(dict(case=args.case, rows=len(result), distinct=len(m.df),
                          matched=int(result.codice_comune.notna().sum()), sha256=digest,
                          match=round(t1-t0,3), output=round(t2-t1,3), total=round(t2-t0,3),
                          peak_MiB=rss)))


if __name__ == "__main__":
    main()
