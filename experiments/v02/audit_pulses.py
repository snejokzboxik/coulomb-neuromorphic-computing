"""Test pulse summation against matched single-pulse controls. Run in a sandbox."""
from pathlib import Path
import csv
import numpy as np
from snn_excitable import build_field9, center9, particles, evolve_snn, analyze_pair_trace

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2] / 'data/v02'
    g = build_field9()
    p = particles(2,d=60.,ne=80000.*1.5**2.5)
    x = np.zeros((2,6))
    x[:,:2] = [[.28,.03],[-.28,-.03]]
    x[:,2] = center9(g,p,260.)
    params = (2500.,80.,260.,-28.,14.)
    with (root/'snn_threshold.csv').open() as f:
        row = next(csv.DictReader(f))
        threshold = float(row['amp_V']) / float(row['mult_Ith'])
    with (root/'pulse_audit.csv').open('x',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('steps fraction amplitude_V gap_cycles status rotation_deg fired peak'.split())
        for steps in (64,128,256):
            _,rest,status = evolve_snn(g,p,x,*params,np.zeros(200),steps)
            assert not status
            for fraction in (.72,.8,.85,.9,.95,.99,1.15):
                for gap in (-1,0,1,2,3,4,6,8,12,16):
                    u = np.zeros(140)
                    u[10:12] = fraction * threshold
                    if gap >= 0:
                        u[12+gap:14+gap] = fraction * threshold
                    trace,_,status = evolve_snn(g,p,rest,*params,u,steps)
                    metrics = analyze_pair_trace(trace) if not status else None
                    writer.writerow([steps,fraction,u[10],gap,status] +
                                    ([np.degrees(metrics['dtheta']),metrics['fired'],metrics['peak']]
                                     if metrics else [np.nan]*3))
