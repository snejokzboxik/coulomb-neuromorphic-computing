"""Fresh 40 um candidate. Fixed absolute voltages, separated and contiguous pulses."""
import csv
import numpy as np
from snn_excitable import build_field9, center9, particles, evolve_snn, analyze_pair_trace, OUT

if __name__ == '__main__':
    g = build_field9()
    p = particles(2)
    x = np.zeros((2,6))
    x[:,:2] = [[.24,.02],[-.24,-.02]]
    x[:,2] = center9(g,p,260.)
    settings = (2100.,80.,260.,-40.,20.)
    reference = 526.8706223060344
    with (OUT/'candidate40.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow('steps fraction amplitude_V gap_cycles status rotation_deg net_flips peak'.split())
        for steps in (48,64,128,256,512):
            _,rest,status = evolve_snn(g,p,x,*settings,np.zeros(180),steps)
            assert not status
            for ratio in (.72,.8,.9,.95,1.,1.15,1.2):
                for gap in (-1,0,1,2,3,4,6,8,12,16,22):
                    u = np.zeros(140)
                    u[8] = ratio*reference
                    if gap >= 0:
                        u[9+gap] = u[8]
                    y,_,status = evolve_snn(g,p,rest,*settings,u,steps)
                    assert not status
                    r = analyze_pair_trace(y)
                    w.writerow([steps,ratio,u[8],gap,status,np.degrees(r['dtheta']),r['n_flips'],r['peak']])
