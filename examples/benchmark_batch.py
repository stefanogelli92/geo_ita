"""Measure repeated municipality matching, including projection and expansion."""
import time
import numpy as np
import pandas as pd
import polars as pl
from geo_ita.batch import enrich
from geo_ita.data import get_df_comuni


def main():
    registry = get_df_comuni()[["denominazione_comune", "sigla"]]
    ids = np.arange(1_000_000)
    frame = registry.iloc[ids % len(registry)].reset_index(drop=True)
    frame.columns = ["city", "prov"]
    frame["id"] = ids
    frame.loc[::100, "city"] = "Unknown"
    frame.loc[::137, "city"] = None
    other = pl.DataFrame(frame.to_dict(orient="list"))
    results = {}
    for data in (frame, other):
        engine = type(data).__module__.split(".")[0]
        times = []
        for i in range(4):
            start = time.perf_counter()
            out = enrich(data, comune="city", provincia="prov")
            times.append(time.perf_counter() - start)
            assert np.array_equal(out["id"].to_numpy(), ids)
            results[engine] = out["codice_comune"].to_numpy(dtype=float) if engine == "pandas" else out["codice_comune"].to_numpy()
            del out
        print(engine, np.median(times[1:]), times, flush=True)
    np.testing.assert_equal(results["pandas"], results["polars"])


if __name__ == "__main__":
    main()
