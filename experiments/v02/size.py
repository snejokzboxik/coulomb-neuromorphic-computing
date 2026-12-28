from responses import *
from concurrent.futures import ThreadPoolExecutor
import csv
G=load()
def probe(job):
    scale,n,A,dc,ne,seed=job
    C,o,h=G
    # Scale all lengths and evaluate the field at x/scale. The z origin in
    # field() is fixed at .025, so shift simulation z by .025*(1-scale).
    g=(C,o*scale,h*scale)
    p=particles(n,40.,ne)
    z=center(g,p,dc)
    x=initial(n,z,seed)
    if seed==1:
        # Independent preparation with a smaller initial transverse spread
        x[:,0:2]*=.85
    u=np.r_[np.zeros(80),rngseq(23,100)]
    y,s=response(g,p,u,start=x,mode='both',A=A,dc=dc,steps=48)
    return job+[z,*s[:6],scales(y[-100:,:,:3].reshape(100,-1)) if not s[0] else np.nan]
if __name__=='__main__':
    jobs=[[scale,n,A,dc,ne,seed] for scale,A,dc,ne in [(1.,2500,260.,80000.),(1.,3400,285.,80000.),(1.2,3600,285.,90000.),(1.4,3800,285.,100000.)] for n in [64,128,256,512] for seed in [1,13]]
    with ThreadPoolExecutor(6) as pool:rows=list(pool.map(probe,jobs))
    with open(out/'size.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('scale N A dc ne seed center_z status cycles min_mm speed radius zmin PR'.split());w.writerows(rows)

