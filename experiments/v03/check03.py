from base import *
from responses import response,rngseq
from scipy.spatial.distance import pdist
def checks():
    p=particles(2)
    x=initial(2,center(G,p,260))
    u=rngseq(7,45)
    for mode in ('dip','both','phase','fm','quad','cap','hom','mix','second'):
        y,s=response(G,p,u,start=x,mode=mode,samples=4)
        b,t=response(G,p,u[:30],start=x,mode=mode,samples=4)
        assert not s[0] and not t[0]
        np.testing.assert_array_equal(y[:120],b)
    S=drive(24)
    S[:,1]=np.linspace(55,107,24)
    S[:,0]+=100*u[:24]
    S[:,2]+=10*u[:24]
    y,s=evolve(G,p,x,S,80.,64,samples=4)
    assert abs(s[-1]-2*np.pi*S[:,1].sum()/80)<1e-9
    assert np.array_equal(y[:48],evolve(G,p,x,S[:12],80.,64,samples=4)[0])
    # Independent free-fall and repulsion check using the first drift.
    p[:,3]=0
    z=np.array([[-.1,0.,2.,0.,0.,0.],[.1,0.,2.,0.,0.,0.]])
    dt=1/8000
    out,s=evolve(G,p,z,drive(1,0.,80.,0.),80.,100,samples=100)
    acc=(out[0,:,:3]-z[:,:3])*2/dt**2
    np.testing.assert_allclose(acc[:,2],-9810,atol=1e-5)
    np.testing.assert_allclose(acc[:,0],np.array([-1,1])*1e9*K*p[0,1]**2/p[0,0]/.2**2,rtol=1e-7)
    z[1,0]=-.07
    assert evolve(G,p,z,S,80.)[1][0]==2
    with (ROOT/'data/three/pnn.csv').open() as fp:
        r=list(csv.DictReader(fp))
    assert len(r)==190 and not any(int(x['failed']) for x in r)
    for n,task,ref in [(2,'moons',.1319),(4,'moons',.1269),(2,'regression',.8162),(4,'regression',.8278)]:
        v=[float(x['test']) for x in r if int(x['N'])==n and x['task']==task and x['steps']=='64' and x['method']=='joint']
        assert abs(np.mean(v)-ref)<.00006
    print('Causality, phase integral, contact, sign, units and archive OK')
if __name__=='__main__':
    checks()
    info=dict(python=platform.python_version(),versions={k:version(k) for k in ('numpy','scipy','scikit-learn','numba','matplotlib')},
              field=hashlib.sha256((ROOT/'data/v02/nominal.npz').read_bytes()).hexdigest())
    (OUT/'environment.json').write_text(json.dumps(info,indent=2))
