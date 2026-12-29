"""Recheck 108 selected two-particle candidates without retuning."""
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import numpy as np
from snn_excitable import build_field9,center9,particles,evolve_snn,analyze_pair_trace,OUT


def check(job):
    row,steps = job
    d,f,a,q,sk,width,threshold = map(float,row)
    w = int(width)
    p = particles(2,d=d,ne=80000*(d/40)**2.5)
    x = np.zeros((2,6))
    x[:,:2] = [[.24,.02],[-.24,-.02]]
    x[:,2] = center9(g,p,260.)
    settings = (a,f,260.,q,sk)
    _,rest,status = evolve_snn(g,p,x,*settings,np.zeros(140),steps)
    def flips(r,gap):
        if status:
            return -1
        u = np.zeros(130)
        u[8:8+w] = threshold*r
        if gap>=0:
            u[8+w+gap:8+2*w+gap] = threshold*r
        y,_,s = evolve_snn(g,p,rest,*settings,u,steps)
        return -1 if s else analyze_pair_trace(y)['n_flips']
    return [*row,steps,*[flips(.72,gap) for gap in (-1,0,1,2,4,12)],flips(1.15,-1),flips(1.15,22)]


if __name__=='__main__':
    g = build_field9()
    with open(sys.argv[1]) as src:
        header,*rows = list(csv.reader(src))
    jobs = [(row,s) for row in rows for s in (128,256)]
    check(jobs[0])
    with (OUT/'atlas_check.csv').open('x',newline='') as fp, ThreadPoolExecutor(6) as pool:
        w = csv.writer(fp)
        w.writerow(header+'steps single gap0 gap1 gap2 gap4 gap12 supra double22'.split())
        w.writerows(pool.map(check,jobs))
