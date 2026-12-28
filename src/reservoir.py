"""A deterministic relative coordinate with the centre of mass compensated."""
import numpy as np
from numba import njit
from model import A, B, D, L, R, f, gam, w

@njit
def trajectory(inputs,a,c,gain,periods,steps):
    # Length unit L. Time in seconds. One input is held across full RF cycles.
    u=np.array([0.,0.,1.])
    v=np.zeros(3)
    dt=1/(f*steps)
    states=np.zeros((len(inputs),6))
    minimum=1.
    maximum=1.
    for i,value in enumerate(inputs):
        tilt=B*gain*value
        for j in range(periods*steps):
            for half in range(2):
                x,y,z=u
                rf=A*np.cos(2*np.pi*(j+half)/steps)
                grad=np.array([(rf-a/2)*x+c*y+tilt*z,(-rf-a/2)*y+c*x,a*z+tilt*x])
                accel=w*w*(u/np.linalg.norm(u)**3-grad)
                if half==0:
                    v+=dt*.5*(accel-gam*v)
                    u+=dt*v
                    r=np.linalg.norm(u)
                    minimum=min(minimum,r)
                    maximum=max(maximum,r)
                    if not (D/L<r<2*R/L):
                        raise ValueError('Pair contact, escape or non-finite state')
                else:
                    v=(v+dt*.5*accel)/(1+dt*.5*gam)
        states[i,:3]=u
        states[i,3:]=v/w
    return states,minimum,maximum

def targets(x,lag):
    # Causal only. Discard all leading rows through lag before fitting.
    past=np.zeros((len(x),lag))
    for j in range(1,lag+1):
        past[j:,j-1]=x[:-j]
    square=(3*past**2-1)/2
    pair=past[:,0]*past[:,1]
    xor=(pair<0).astype(float)
    parity=(np.sum(past[:,:3]>0,axis=1)%2).astype(float)
    narma=np.zeros(len(x))
    u=(x+1)*.25
    for i in range(10,len(x)):
        narma[i]=.3*narma[i-1]+.05*narma[i-1]*narma[i-10:i].sum()+1.5*u[i-9]*u[i]+.1
    return np.column_stack([past,square,pair,xor,parity,narma])

def readout(train,valid,test,labels,alphas):
    x,y,z=train,valid,test
    a,b,_=labels
    mean=x.mean(0)
    scale=np.maximum(x.std(0),1e-12)
    X=(x-mean)/scale
    Y=(y-mean)/scale
    Z=(z-mean)/scale
    centre=a.mean(0)
    coefs=np.stack([np.linalg.solve(X.T@X+k*np.eye(X.shape[1]),X.T@(a-centre)) for k in alphas])
    losses=((Y@coefs+centre-b)**2).mean(axis=1)
    choices=losses.argmin(axis=0)
    W=coefs[choices,:,np.arange(len(choices))].T
    return Z@W+centre,choices


