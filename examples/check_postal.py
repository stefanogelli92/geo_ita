"""Run a small offline CAP check with a local Garda archive."""
import argparse
import pandas as pd
from geo_ita.batch import check_quality
from geo_ita.postal import PostalIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?")
    parser.add_argument("--polars", action="store_true")
    args = parser.parse_args()
    rows = {"city": ["Pratoo", "Pratoo", "Roma"], "zip": ["59100", "20121", "00184"]}
    if args.polars:
        import polars as pl
        frame = pl.DataFrame(rows)
    else:
        frame = pd.DataFrame(rows)
    audit = check_quality(frame, comune="city", cap="zip", reference=PostalIndex(args.archive))
    columns = ["city", "zip", "cap_status", "cap_veto", "denominazione_comune_correction",
               "cap_rejected_proposal", "solved"]
    print(audit.select(columns) if args.polars else audit[columns].to_string(index=False))


if __name__ == "__main__":
    main()
