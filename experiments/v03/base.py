"""Utilities for the five-conductor PNN study. All distances in mm."""
import os,sys,json,hashlib,csv,platform,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src/v02'),str(ROOT/'experiments/v02')]
from motion import particles,drive,initial,center,evolve,field,load,K
G=load()
OUT=ROOT/'data/v03'
CFG=json.loads((ROOT/'configs/v03/pnn.json').read_text())
CACHE=ROOT/'runs'/CFG['run']
CACHE.mkdir(parents=True,exist_ok=True)
def csvout(key,rows):
    rows=list(rows)
    path=OUT/(key+'.csv')
    tmp=path.with_suffix('.partial')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,path)

def jobs(name,jobs,fn):
    """Write one atomic checkpoint per independent unit. Resume only identical code."""
    folder=CACHE/name
    folder.mkdir(exist_ok=True)
    def one(pair):
        i,job=pair
        path=folder/f'{i}.json'
        if path.exists():
            obj=json.loads(path.read_text())
            assert obj['job']==str(job)
            return obj['rows']
        rows=fn(job)
        tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps(dict(job=str(job),rows=rows)))
        os.replace(tmp,path)
        return rows
    with ThreadPoolExecutor(CFG['threads']) as pool:
        rows=[r for batch in pool.map(one,enumerate(jobs)) for r in batch]
    csvout(name,rows)
    return rows

