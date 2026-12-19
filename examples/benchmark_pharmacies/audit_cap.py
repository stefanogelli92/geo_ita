"""Read-only comparison of Garda CAP, ISTAT and the benchmark's active pharmacy rows."""
import argparse
import hashlib
import json
from zipfile import ZipFile
from collections import defaultdict, Counter
from pathlib import Path
import pandas as pd
from geo_ita.data import get_df_comuni

def audit(archive, pharmacies, rows):
    with ZipFile(archive) as z:
        pairs = pd.read_csv(z.open('csv/gi_cap.csv'), sep=';', dtype=str, keep_default_na=False)
    registry = get_df_comuni()
    codes = set(registry.codice_comune.astype(int).astype(str).str.zfill(6))
    by_cap, by_code = defaultdict(set), defaultdict(set)
    valid = pairs.cap.str.fullmatch('[0-9]{5}') & pairs.codice_istat.str.fullmatch('[0-9]{6}')
    for code, cap in pairs.loc[valid, ['codice_istat','cap']].itertuples(index=False,name=None):
        by_cap[cap].add(code)
        by_code[code].add(cap)
    stats = dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                 pharmacy_sha256=hashlib.sha256(pharmacies.read_bytes()).hexdigest(),
                 rows=len(pairs),invalid=int((~valid).sum()),duplicate=int(pairs.duplicated().sum()),
                 registry=len(codes),covered=len(codes & by_code.keys()),
                 missing_codes=sorted(codes-by_code.keys()),extra_codes=sorted(by_code.keys()-codes),
                 multicaps=sum(len(by_code[c])>1 for c in codes),caps=len(by_cap),
                 unique_caps=sum(len(v)==1 for v in by_cap.values()))
    raw=pd.read_csv(pharmacies,sep=';',dtype=str,keep_default_na=False)
    ref=pd.read_csv(rows,dtype=str,keep_default_na=False)
    if not ref.row_id.is_unique:
        raise ValueError('Duplicate row identifiers')
    subsets=defaultdict(Counter)
    for r in ref.itertuples(index=False):
        source=raw.iloc[int(r.row_id)]
        if (source.cod_farmacia,source.comune,source.cod_comune.zfill(6)) != (r.cod_farmacia,r.comune,r.declared_code):
            raise ValueError('Different source CSV')
        cap=source.cap.strip()
        candidates=by_cap.get(cap,set())
        expected=r.reference_code_expected
        status=('no_reference' if not expected else 'unknown_cap' if not candidates else
                'incompatible' if expected not in candidates else
                'unique_agreement' if len(candidates)==1 else 'shared_agreement')
        subsets['active'][status]+=1
        if not expected:
            continue
        if not r.geo_name_osm:
            subsets['unresolved_name'][status]+=1
            if len(candidates)==1:
                subsets["unresolved_unique_cap"][status]+=1
        if r.geo_frazione_osm and r.geo_frazione_osm!=expected:
            subsets['locality_disagreement'][status]+=1
            case=('unknown' if not candidates else 'both' if {expected,r.geo_frazione_osm}<=candidates
                  else 'reference_only' if expected in candidates else
                  'prediction_only' if r.geo_frazione_osm in candidates else 'neither')
            subsets['locality_comparison'][case]+=1
    stats['pharmacy_comparison']=dict(subsets)
    return stats

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','pharmacies','rows'):
        parser.add_argument('--'+name,required=True,type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
