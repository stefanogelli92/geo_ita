"""Measure conflicts for both agreeing and disagreeing pharmacy predictions."""
import argparse
import pandas as pd
from geo_ita.postal import PostalIndex


def review(archive, pharmacies, rows):
    index = PostalIndex(archive)
    raw = pd.read_csv(pharmacies, sep=";", dtype=str, keep_default_na=False)
    data = pd.read_csv(rows, dtype=str, keep_default_na=False)
    source = raw.iloc[data.row_id.astype(int)].reset_index(drop=True)
    if (not data.row_id.is_unique or not data.cod_farmacia.equals(source.cod_farmacia)
            or not data.declared_code.equals(source.cod_comune.str.zfill(6))):
        raise ValueError("Check input snapshot and row alignment")
    for field in ("reference_code_expected", "geo_name_osm", "geo_frazione_osm"):
        keep = data.reference_code_expected.ne("") & data[field].ne("")
        agree = data.loc[keep, field].eq(data.loc[keep, "reference_code_expected"])
        status = [index.status(c, k) for c, k in zip(source.cap[keep], data.loc[keep, field])]
        print(field, pd.crosstab(agree.rename("agrees"), status).to_string(), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pharmacies", "rows"):
        parser.add_argument("--" + name, required=True)
    review(**vars(parser.parse_args()))
