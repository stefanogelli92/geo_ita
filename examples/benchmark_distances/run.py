"""Run one workload per fresh process; select baseline or current via PYTHONPATH."""
import argparse
import gc
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import psutil
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from geo_ita.src import _data_enrichment as api


def pharmacies(path):
    raw = pd.read_csv(path,sep=";",dtype=str,keep_default_na=False)
    start = pd.to_datetime(raw.data_inizio_validita,format="%d/%m/%Y",errors="coerce")
    end = pd.to_datetime(raw.data_fine_validita,format="%d/%m/%Y",errors="coerce")
    date = pd.Timestamp("2026-12-18")
    active = raw[(start<=date)&(raw.data_fine_validita.eq("-")|(end>=date))]
    lon,lat = (pd.to_numeric(active[col].str.replace(",",".",regex=False),errors="coerce")
               for col in ("longitudine","latitudine"))
    df = pd.DataFrame(dict(lon=lon,lat=lat))
    return df[lon.between(-180,180)&lat.between(-90,90)].reset_index(drop=True)


def population(folder, regional):
    # Read only files generated locally by prepare.py.
    frames=[]
    for src in sorted(folder.glob("part-*.pkl")):
        part=pd.read_pickle(src)
        if regional:
            part=part[part.Lon.between(10.65,11.55)&part.Lat.between(43.55,44.1)].copy()
        frames.append(part)
    data=pd.concat(frames,ignore_index=True)
    data["Population"]=data.Population/10
    return data


def utm(points, radius, pop):
    project=Transformer.from_crs(4326,32632,always_xy=True).transform
    tree=cKDTree(np.column_stack(project(points.lon,points.lat)))
    if pop is None:
        edges=tree.query_pairs(radius,output_type="ndarray")
        graph=csr_matrix((np.ones(len(edges)),edges.T),shape=(len(points),)*2)
        return connected_components(graph,directed=False)[1]
    result=np.zeros(len(points))
    for start in range(0,len(pop),250000):
        part=pop.iloc[start:start+250000]
        cells=cKDTree(np.column_stack(project(part.Lon,part.Lat)))
        pairs=tree.sparse_distance_matrix(cells,radius,output_type="ndarray")
        np.add.at(result,pairs['i'],part.Population.to_numpy()[pairs['j']])
    return np.round(result,8).astype(int)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pharmacies",type=Path,required=True)
    parser.add_argument("--parts",type=Path)
    parser.add_argument("--case",choices=["groups","regional","national"],required=True)
    parser.add_argument("--method",choices=["api","utm"],default="api")
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    points=pharmacies(a.pharmacies)
    pop=None
    radius=500
    if a.case!="groups":
        if a.parts is None:
            parser.error("--parts required for population")
        if a.case=="regional":
            points=points[points.lon.between(10.7,11.5)&points.lat.between(43.6,44.05)].reset_index(drop=True)
        else:
            points=points.iloc[np.linspace(0,len(points)-1,32,dtype=int)].reset_index(drop=True)
        pop=population(a.parts,a.case=="regional")
    frame=gpd.GeoDataFrame(points.copy(),geometry=gpd.points_from_xy(points.lon,points.lat),crs=4326)
    process=psutil.Process()
    stop=threading.Event()
    gc.collect()
    first=process.memory_info().rss
    samples=[first]
    def poll():
        while not stop.wait(.002):
            samples.append(process.memory_info().rss)
    watcher=threading.Thread(target=poll)
    watcher.start()
    start=time.perf_counter()
    try:
        if a.method=="utm":
            result=utm(points,radius,pop)
        elif pop is None:
            result=api.aggregate_point_by_distance(frame,radius).aggregation_code.to_numpy()
        else:
            with patch.object(api,'get_high_resolution_population_density_df',return_value=pop):
                result=api.get_population_nearby(frame,radius).population.to_numpy()
        elapsed=time.perf_counter()-start
        samples.append(process.memory_info().rss)
    finally:
        stop.set()
        watcher.join()
    np.save(a.output,result)
    print(json.dumps(dict(case=a.case,method=a.method,rows=len(frame),cells=0 if pop is None else len(pop),
                          seconds=round(elapsed,5),extra_MiB=round((max(samples)-first)/2**20,2),
                          peak_MiB=round(max(samples)/2**20,2),
                          groups=len(set(result)) if pop is None else None)))
if __name__=="__main__":
    main()
