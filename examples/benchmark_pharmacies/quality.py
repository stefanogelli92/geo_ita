"""Profile every active pharmacy. Recheck proposals on a private copy."""
import argparse
from pathlib import Path
import logging
import pandas as pd
from geo_ita.batch import check_quality
from .benchmark_base import read_pharmacies

FIELDS = {"comune": "denominazione_comune", "sigla_provincia": "denominazione_provincia",
          "regione": "denominazione_regione", "cap": "cap", "cod_comune": "istat"}


def profile(frame, options):
    results = check_quality(frame, **options)
    assert results.index.equals(frame.index)
    assert results.row_id.equals(frame.row_id)
    patched = frame.copy()
    for key, prefix in FIELDS.items():
        proposal = prefix + "_correction"
        if proposal in results:
            selected = results.solved & results[proposal].notna()
            patched.loc[selected, key] = results.loc[selected, proposal]
    again = check_quality(patched, **options)
    assert not (results.solved & ~results.check).any()
    passed = results.solved & ~again.check
    report = dict(rows=len(frame), flagged=int(results.check.sum()),
                  complete=int(results.solved.sum()), partial=int(results.quality_status.eq("partial").sum()),
                  passed_recheck=int(passed.sum()), review=int((results.check & ~passed).sum()),
                  candidate=int(results.municipality_candidate.notna().sum()))
    if "cap" in options:
        report.update(cap_issues=int(results.cap_check.sum()), cap_proposals=int(results.cap_correction.notna().sum()))
    results["passed_recheck"] = passed
    return results, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--date", default="2026-12-18")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    _, data = read_pharmacies(args.csv, pd.Timestamp(args.date))
    frame = data[["row_id", "cod_farmacia", *FIELDS, "latitude", "longitude"]]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    names = dict(comune="comune", provincia="sigla_provincia")
    full = dict(**names, regione="regione", codice_comune="cod_comune",
                longitude="longitude", latitude="latitude")
    no_points = dict(**names, regione="regione", codice_comune="cod_comune", cap="cap")
    for label, config in [("names", names), ("without_cap", full),
                          ("with_cap", dict(**full, cap="cap")), ("no_points", no_points)]:
        out, report = profile(frame, config)
        print(label, report, flush=True)
        if args.out:
            out.to_csv(args.out / (label + ".csv"), index=False)


if __name__ == "__main__":
    main()
