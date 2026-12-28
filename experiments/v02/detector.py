"""Read one phase bit from simulated two-dimensional x,z images."""
from phase import *
from summary import write
def features(y):
    x=y-y.mean(axis=1,keepdims=True)
    return np.stack([(x[:,:,i]*x[:,:,j]).mean(1) for i,j in [(0,0),(0,1),(1,1)]],axis=1)
ref=steady(G,steps=128)[0]
v=features(ref[-2:,:,[0,2]])
template=v[0]-v[1]
# Thermal runs were prepared under an identical reference phase.
def trial(seed):
    rows=[]
    for t in (0,1):
        for extra in (0,1):
            b=1+extra/60;S=drive(160,A,f)
            S[:60,1]*=b;S[:60,0]*=b**1.7
            z,s=evolve(G,P,ref[-2+t],S,f,128,temp=296.,seed=seed)
            assert not s[0]
            for sigma in [0.,.5,1.,2.,5.,10.,20.]:
                x=z[-40:,:,[0,2]]+np.random.default_rng(7300+seed*4+t*2+extra).normal(size=(40,8,2))*sigma*.001
                sig=features(x)
                for frames in (2,10,40):
                    h=sig[-frames:];diff=(h[::2]-h[1::2]).mean(0)
                    value=diff@template/(template@template)
                    expected=(-1)**(t+1+extra)
                    rows.append([seed,t,extra,sigma,frames,value,int(value*expected>0)])
    return rows
with ThreadPoolExecutor(6) as pool:
    write('detector','seed initial extra sigma_um frames score correct'.split(),sum(pool.map(trial,range(210,235)),[]))
y=np.load(out/'trace8_2343.75.npz')['trajectory'][:,:,:3]
c=np.fft.rfft(y-y.mean(0),axis=0)[100]*2/len(y)
np.savetxt(out/'phase_particles.csv',np.c_[abs(c)*1e3,np.angle(c)],delimiter=',',header='ax_um,ay_um,az_um,phix,phiy,phiz')

