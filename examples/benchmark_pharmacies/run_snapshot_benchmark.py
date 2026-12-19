from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path.cwd()))
import pandas as pd, numpy as np, geopandas as gpd
import json, time, hashlib, traceback, logging
from benchmark_base import read_pharmacies, code, normalize, independent_audit, aggregate_unique, classification_metrics
from geo_ita.src import config as cfg
from geo_ita.src.definition import root_path
from geo_ita.data import get_df_comuni,get_df_province,get_df_regioni
from geo_ita.data_enrichment import AddGeographicalInfo, get_city_from_coordinates
from geo_ita.src._administrative_history import OLD_CODE, CURRENT_CODE
logging.disable(logging.WARNING)
parser=argparse.ArgumentParser(description="Evaluate the installed geo_ita snapshot against the pharmacy registry")
parser.add_argument("--pharmacies",type=Path,required=True)
parser.add_argument("--as-of",default="2026-12-18")
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args()
if args.out.exists() and any((args.out/n).exists() for n in ("summary.json","metrics.csv","rows.csv")):
 parser.error("Choose a fresh output directory")
raw, active=read_pharmacies(args.pharmacies,pd.Timestamp(args.as_of))
ref=pd.read_pickle(root_path/cfg.registry_comuni['path'])
reg=pd.DataFrame({'code':ref[CURRENT_CODE].map(code),'name':ref['Denominazione in italiano'],'multilingual':ref['Denominazione (Italiana e straniera)'],'other':ref['Denominazione (Italiana e straniera)'].astype(str).str.split('/').str[-1], 'province':ref['Sigla automobilistica'], 'old_code':ref[OLD_CODE].map(code)})
current=get_df_comuni()
shapes=gpd.GeoDataFrame(current[[cfg.TAG_CODICE_COMUNE,cfg.TAG_COMUNE,'geometry']].copy(),geometry='geometry',crs=cfg.SHAPE_CRS).rename(columns={cfg.TAG_COMUNE:'COMUNE'})
shapes['code']=shapes[cfg.TAG_CODICE_COMUNE].map(code)
assert shapes.code.is_unique and set(shapes.code)==set(reg.code)
assert str(shapes.crs.to_epsg())=='32632'
shapes.geometry=shapes.geometry.make_valid()
print('audit start',flush=True)
start=time.perf_counter()
r,aliases=independent_audit(active,reg,shapes)
print('audit complete',round(time.perf_counter()-start,2),flush=True)
old_pairs=reg.dropna(subset=['old_code']).groupby('old_code').code.agg(lambda v: next(iter(set(v))) if len(set(v))==1 else None)
expected=r.declared_code.where(r.code_current,r.declared_code.map(old_pairs))
r['reference_code_expected']=expected
known=r.code_current
old=~known & expected.notna()
r['exact_code']=r.declared_code.where(known)
def direct_name_key(n,p):
 return (str(n).strip().casefold(),str(p).strip().upper())
from collections import defaultdict
exact=defaultdict(set)
for row in reg.itertuples(index=False):
 for nm in (row.name,row.multilingual,row.other):
  if pd.notna(nm) and str(nm).strip(): exact[direct_name_key(nm,row.province)].add(row.code)
r['name_exact']=[next(iter(v)) if len(v)==1 else None for v in (exact.get(direct_name_key(n,p),set()) for n,p in zip(r.comune,r.sigla_provincia))]
times={}
def stage(data,tag,osm=False,prov=True):
 t=time.perf_counter()
 m=AddGeographicalInfo(data.copy())
 m.set_comuni_tag(tag)
 if prov: m.set_province_tag('sigla_provincia')
 m.run_simple_match()
 if osm: m.run_find_frazioni_local()
 out=m.get_result()
 out['prediction']=out[cfg.TAG_CODICE_COMUNE].map(code)
 result=aggregate_unique(out,'prediction',data.row_id)
 print('stage',tag,'osm',osm,'matched',result.notna().sum(),'rows',len(result),'seconds',round(time.perf_counter()-t,2),flush=True)
 return result,round(time.perf_counter()-t,3)
for method,tag,osm,province in [('geo_code','declared_code',False,False),('geo_name','comune',False,True),('geo_name_osm','comune',True,True)]:
 try:
  r[method],times[method]=stage(r[['row_id',tag,'sigla_provincia']],tag,osm,province)
 except Exception as e:
  print(method,'ERROR',type(e).__name__,str(e)[:500],flush=True); traceback.print_exc()
loc=r.loc[r.frazione.str.strip().ne('-') & r.frazione.str.strip().ne(''),['row_id','frazione','sigla_provincia']].copy()
print('nonblank frazione',len(loc),flush=True)
if len(loc):
 for method,osm in [('geo_frazione',False),('geo_frazione_osm',True)]:
  try:
   pred,times[method]=stage(loc,'frazione',osm)
   r[method]=pd.Series(pred.values,index=loc.index)
  except Exception as e:
   print(method,'ERROR',type(e).__name__,str(e)[:500],flush=True); traceback.print_exc()
metrics=[]
for m in ['exact_code','geo_code','name_exact','baseline_code','geo_name','geo_name_osm']:
 if m in r:
  for group,mask in [('all_with_known_reference',expected.notna()),('current_codes',known),('official_old_codes',old)]:
   res=classification_metrics(expected.where(mask),r[m])
   metrics.append({'method':m,'group':group,**res,'resolved_all':int(r[m].notna().sum())})
if len(loc):
 for m in ['geo_frazione','geo_frazione_osm']:
  if m in r:
   metrics.append({'method':m,'group':'nonblank_frazione_known_reference',**classification_metrics(expected.loc[loc.index],r[m].loc[loc.index]),'resolved_all':int(r[m].notna().sum())})
valid=r.loc[r.valid_coordinates,['row_id','latitude','longitude']].copy()
try:
 t=time.perf_counter()
 out=get_city_from_coordinates(valid,latitude_column='latitude',longitude_column='longitude')
 by_name=defaultdict(set)
 for c,n,p in zip(current[cfg.TAG_CODICE_COMUNE],current[cfg.TAG_COMUNE],current[cfg.TAG_SIGLA]):
  by_name[(normalize(n),normalize(p))].add(code(c))
 out['prediction']=[next(iter(v)) if len(v)==1 else None for v in (by_name.get((normalize(n),normalize(p)),set()) for n,p in zip(out[cfg.TAG_COMUNE],out[cfg.TAG_SIGLA]))]
 r['geo_spatial']=aggregate_unique(out,'prediction',r.row_id)
 times['geo_spatial']=round(time.perf_counter()-t,3)
 metrics.append({'method':'geo_spatial','group':'unique_spatial_polygon',**classification_metrics(r.spatial_code,r.geo_spatial),'resolved_all':int(r.geo_spatial.notna().sum())})
except Exception as e:
 print('geo_spatial ERROR',type(e).__name__,str(e)[:500],flush=True); traceback.print_exc()
summary={'as_of':args.as_of,'reference':'2026-01-01 uploaded registry; detailed ISTAT polygons','all_records':len(raw),'active_records':len(r),'active_ids':int(r.cod_farmacia.nunique()),'no_current_code':int((~known).sum()),'official_old_code':int(old.sum()),'unverified_reference':int(expected.isna().sum()),'valid_coordinates':int(r.valid_coordinates.sum()),'valid_declared_polygon':int(r.distance_m.notna().sum()),'outside_declared_polygon':int(r.distance_m.gt(0).sum()),'outside_over_1km':int(r.distance_m.gt(1000).sum()),'outside_over_10km':int(r.distance_m.gt(10000).sum()),'spatial_codes_unique':int(r.spatial_code.notna().sum()),'spatial_agrees_expected':int(r.spatial_code.eq(expected).sum()),'spatial_and_expected_available':int((r.spatial_code.notna()&expected.notna()).sum()),'name_disagreement_current':int(r.name_disagrees.sum()),'fractions_supplied':len(loc),'times':times,'sha256_csv':hashlib.sha256(args.pharmacies.read_bytes()).hexdigest()}
if 'geo_code' in r: summary['historical_resolved_without_direct_current']=int((~known & r.geo_code.notna()).sum()); summary['historical_resolved_without_crosswalk']=int((expected.isna() & r.geo_code.notna()).sum())
metrics=pd.DataFrame(metrics).rename(columns={"correct":"agree", "incorrect":"disagree", "accuracy_on_resolved":"agreement_on_resolved", "correct_share":"agreement_share"})
print(json.dumps(summary,indent=2),flush=True); print(metrics.to_string(index=False),flush=True)
args.out.mkdir(parents=True,exist_ok=True)
(args.out/'summary.json').write_text(json.dumps(summary,indent=2))
metrics.to_csv(args.out/'metrics.csv',index=False)
cols=['row_id','cod_farmacia','comune','sigla_provincia','frazione','declared_code','reference_code_expected','code_current','name_disagrees','spatial_code','spatial_name','distance_m','exact_code','name_exact','baseline_code']+[c for c in r if c.startswith('geo_')]
r[cols].to_csv(args.out/'rows.csv',index=False)
