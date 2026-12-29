"""Replay selected corrected rows without touching any published data."""
from pathlib import Path
import sys,os,csv
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/v04'))
import benchmarks04, controls04, params04, memory04, robustness04

def verify(file,results):
    with (ROOT/'data/review'/f'{file}.csv').open() as f:
        rows=list(csv.DictReader(f))
    numeric={'value','PR','dim','narma10','dxor12','eps_null','dambre_floor','max_Re'}
    for item in results:
        keys=[k for k in item if k in ('N','N_ref','seed','readout','task','model','encoding',
              'temp_K','sigma_um','dim_group','param','device','perturbation','level')]
        matches=[r for r in rows if all(r[k]==str(item[k]) for k in keys) and
                 ('param' not in item or float(r['value'])==item['value'])]
        if len(matches)!=1: raise ValueError((file,keys,len(matches),item))
        for k,v in item.items():
            if k in numeric or not isinstance(v,str):
                np.testing.assert_allclose(float(matches[0][k]),v,atol=1.e-8,rtol=1.e-7,equal_nan=True,err_msg=k)
            else: assert matches[0][k]==v
    print(file,len(results),'matched',flush=True)

if __name__=='__main__':
    verify('benchmarks_main',benchmarks04._job((8,'combined',0)))
    verify('memory_readouts',memory04._readout_job((8,0,'combined',296.,.5))[0])
    verify('param_1d_sweeps',[params04._sweep_job(('eta_scale',.25,8,0))])
    verify('controls_matched',controls04._job((0,controls04._get_eq_model(4),controls04._get_eq_model(8))))
    verify('robustness_sweep',robustness04._rob_job((8,'charge',.02,0,robustness04._fit_nominal_models(8))))

