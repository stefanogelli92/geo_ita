"""Reproduce the library's stored population precision while reading the HDX source in chunks."""
import argparse
from pathlib import Path
import pandas as pd

def prepare(source, target):
    total = 0
    target.mkdir(parents=True, exist_ok=False)
    for i, block in enumerate(pd.read_csv(source, chunksize=500000)):
        block.columns = ["Lon","Lat","Population"]
        for col in ("Lon", "Lat"):
            block[col] = block[col].astype("float32")
        block["Population"] = (block.Population * 10).round().astype("int32")
        block = block[block.Population > 0]
        total += len(block)
        block.to_pickle(target/f"part-{i:04d}.pkl")
    print(total)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    args = p.parse_args()
    prepare(args.source,args.target)
