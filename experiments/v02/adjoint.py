from train import *
from summary import write
from scipy.optimize import minimize
# Four-cycle discrete adjoint for a pair with fixed physical preparation.
p=particles(2);a0=2500.;d0=260.
x0=evolve(G,p,initial(2,center(G,p,d0)),drive(250,a0),80.,96)[0][-1].ravel()
scale=np.tile([1.,1.,1.,500.,500.,500.],2)
def advance(x,theta,u):
    A=a0+200*theta[0];dc=d0+12*theta[1]
    S=drive(1,A,80.,dc)
    S[0,3]+=5*u[0];S[0,2]+=8*u[1]
    z,s=evolve(G,p,(x*scale).reshape(2,6),S,80.,96)
    assert not s[0]
    return z[-1].ravel()/scale
def loss(th,u,t,grad=False):
    xs=[x0/scale]
    for i in range(4):xs.append(advance(xs[-1],th,u))
    # fixed readout of mean z relative to preparation
    w=np.zeros(12);w[[2,8]]=10.
    err=w@(xs[-1]-xs[0])-t
    if not grad:return err**2/2
    adj=err*w;res=np.zeros(2)
    for x in xs[-2::-1]:
        for i,h in enumerate(np.eye(2)*1e-5):
            res[i]+=adj@(advance(x,th+h,u)-advance(x,th-h,u))/2e-5
        adj=np.array([adj@(advance(x+h,th,u)-advance(x-h,th,u))/2e-7 for h in np.eye(12)*1e-7])
    return err**2/2,res
def train(args):
    u,t=args
    th=np.array([.1,-.1]);L,g=loss(th,u,t,True)
    fd=np.array([(loss(th+h,u,t)-loss(th-h,u,t))/2e-4 for h in np.eye(2)*1e-4])
    return [L,*g,*fd]
if __name__=='__main__':
    X,y=generate('regression',16,817)
    with ThreadPoolExecutor(6) as pool:r=list(pool.map(train,zip(X,y)))
    write('gradients','loss adj_A adj_dc fd_A fd_dc'.split(),r)
    def obj(th):
        with ThreadPoolExecutor(6) as pool:
            vals=list(pool.map(lambda z:loss(th,*z,True),zip(X,y)))
        return np.mean([a for a,b in vals]),np.mean([b for a,b in vals],0)
    t=minimize(obj,[0.,0.],jac=True,method='L-BFGS-B',bounds=[(-1,1)]*2,options={'maxiter':12})
    U,T=generate('regression',200,814)
    np.savetxt(out/'adjoint.txt',[[*th,np.mean([loss(th,x,y0) for x,y0 in zip(U,T)])] for th in (np.zeros(2),t.x)])

