from memory import *
from summary import write
def study(job):
    n,scale,seed=job
    C,o,h=G;g=C,o*scale,h*scale
    p=particles(n);z=center(g,p,285.)
    x=initial(n,z,seed)
    # Track the sampled geometric aperture conservatively using the base guard.
    y,s=response(g,p,np.r_[np.zeros(80),rngseq(23,100)],start=x,steps=48,mode='both',A=3400.,dc=285.)
    return job+[z,*s[:6]]
jobs=[[n,k,i] for n in [128,256,512] for k in [1.,1.2,1.4] for i in [13,16]]
with ThreadPoolExecutor(5) as pool:
    write('aperture','N scale seed z0 status cycles min_mm peak_speed max_r min_z'.split(),list(pool.map(study,jobs)))

