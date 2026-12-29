"""Independent four-well audit. No passive Coulomb links between separate wells."""
import csv
from itertools import product
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from motion import load, field, center, particles, out

G = load()
P = particles(1)
z0 = center(G,P,260.)
graphs = dict(ring=[1,0,1,1,0,1],diamond=[1,1,0,1,1,1],
              weighted=[2,1,0,1,2,1],complete=[1]*6)
patterns = np.array([[1,1,-1,-1],[1,-1,1,-1]],float)
spins = np.array(list(product([-1.,1.], repeat=4)))


@njit(nogil=True,cache=True)
def simulate(g,p,z,start,seq,h,steps,seed):
    # Staggered velocity. Finish each period with its own voltage.
    dt = 1/(60*steps)
    np.random.seed(seed)
    x = np.zeros((4,3))
    x[:,0] = start
    x[:,2] = z
    v = np.zeros_like(x)
    a = np.zeros_like(x)
    u = np.zeros(5)
    u[4] = 260.
    y = np.zeros((len(seq),4))
    mass,q,d,gamma = p[0]
    sigma = np.sqrt(2*gamma*1.380649e-23*296*dt/mass)*1000
    for t in range(len(seq)*steps+1):
        k = max(0,(t-1)//steps)
        rf = seq[k]*np.cos(2*np.pi*(t%steps)/steps)
        u[0]=u[2]=rf
        u[1]=u[3]=-rf
        for i in range(4):
            if not (.4 <= x[i,2] <= 6.1 and x[i,0]**2+x[i,1]**2<=6.25):
                return y,1
            e = field(x[i,0],x[i,1],x[i,2],u,g)
            for b in range(3):
                a[i,b] = q/mass*1e6*e[b]
            a[i,2] -= 9810.
            for j in range(4):
                a[i,0] += h[i,j]*x[j,0]
        for i in range(4):
            speed = np.sqrt(v[i,0]**2+v[i,1]**2+v[i,2]**2)
            drag = gamma*(1+.15*(.0012*speed*d/1.82e-5)**.687)
            if t and t%steps==0:
                y[k,i] = x[i,0]
            if t == len(seq)*steps:
                continue
            jump = t%steps==0 and seq[t//steps]!=seq[k]
            if jump:
                r = seq[t//steps]
                e = field(x[i,0],x[i,1],x[i,2],np.array([r,-r,r,-r,260.]),g)
                old = field(x[i,0],x[i,1],x[i,2],u,g)
            for b in range(3):
                if t:
                    v[i,b] = (v[i,b]+.5*dt*a[i,b])/(1+.5*dt*drag)+sigma*np.random.randn()
                if jump:
                    a[i,b] += q/mass*1e6*(e[b]-old[b])
                v[i,b] += .5*dt*(a[i,b]-drag*v[i,b])
                x[i,b] += dt*v[i,b]
    return y,0


def trial(job):
    name,steps,sd,enabled = job
    if name=='recall':
        target = patterns[sd//12]
        init = .06*target
        init[(sd%12)//3] *= -1
        seq = np.full(180,3150.)
        h = -250.*(patterns.T@patterns/2-np.eye(4))
    else:
        w = np.zeros((4,4))
        w[np.triu_indices(4,1)] = graphs[name]
        w += w.T.copy()
        h = 350.*w/w.sum(1).max()
        init = np.random.default_rng(12000+sd).normal(0,.04,4)
        seq = np.r_[np.linspace(.92,1,130),np.ones(130)]*3150
    y,status = simulate(G,P,z0,init,seq,h*enabled,steps,25000+sd)
    diff = y[-24::2]-y[-23::2]
    dem = diff.mean(0)
    s = np.sign(dem)
    valid = not status and min(abs(dem))>.005
    steady = valid and np.all(np.sign(diff)==s)
    if name=='recall':
        ok = abs(s@target)==4
    else:
        ok = s@w@s == ((spins@w)*spins).sum(1).min()
    return [*job,status,min(abs(dem)),int(valid),int(steady),int(valid and ok),int(steady and ok),*s]


if __name__=='__main__':
    jobs = [(name,steps,i,on) for name in [*graphs,'recall'] for steps in (48,96,192)
            for i in range(24 if name=='recall' else 30) for on in (0,1)]
    trial(jobs[0])
    with (out/'onn_audit.csv').open('x',newline='') as f, ThreadPoolExecutor(5) as pool:
        w = csv.writer(f)
        w.writerow('task steps draw enabled status min_mm valid steady success steady_success s1 s2 s3 s4'.split())
        w.writerows(pool.map(trial,jobs))
