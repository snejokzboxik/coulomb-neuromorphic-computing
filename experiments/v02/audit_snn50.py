"""Selected result from atlas_check, not independent model selection."""
import csv
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from snn_excitable import (build_field9, center9, particles, evolve_snn,
                           analyze_pair_trace, verify_dop853, OUT)


def check(job):
    method,gap,draw = job
    u = np.zeros(130)
    u[8:10] = .72*445.31
    if gap>=0:
        u[10+gap:12+gap] = u[8]
    if method=='DOP853':
        y = verify_dop853(g,p,rest,*settings,u)
    else:
        y,_,s = evolve_snn(g,p,rest,*settings,u,256,temp=296.,seed=70100+draw)
        if s:
            return [*job,s,np.nan,np.nan,np.nan]
    r = analyze_pair_trace(y)
    return [*job,0,r['n_flips'],np.degrees(r['dtheta']),np.min(np.linalg.norm(y[:,0]-y[:,1],axis=1))]


if __name__=='__main__':
    g = build_field9()
    p = particles(2,d=50.,ne=80000*1.25**2.5)
    x = np.zeros((2,6))
    x[:,:2] = [[.24,.02],[-.24,-.02]]
    x[:,2] = center9(g,p,260.)
    settings = (2500.,80.,260.,-40.,8.)
    _,rest,status = evolve_snn(g,p,x,*settings,np.zeros(140),256)
    assert not status
    # Paired thermal draws across gaps. Same initial state.
    jobs = [('296K',gap,i) for i in range(20) for gap in (-1,0,1,2,4,12)]
    with (OUT/'candidate50.csv').open('x',newline='') as f, ThreadPoolExecutor(5) as pool:
        w = csv.writer(f)
        w.writerow('method gap draw status net_flips rotation_deg min_strobe_mm'.split())
        w.writerows(pool.map(check,jobs))
        for gap in (-1,0,1,2,4,12):
            w.writerow(check(('DOP853',gap,-1)))
