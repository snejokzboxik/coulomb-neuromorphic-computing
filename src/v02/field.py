"""Open-boundary single-layer collocation. Coordinates in mm, gradients V/mm."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from scipy.ndimage import spline_filter
from numba import njit,prange
from math import pi,sqrt
base=Path(__file__).resolve().parents[2]
out=base/'data/v02'
def panels(n=10,length=16,start=-3,cap=3,box=0,offset=0):
    points=[]; sizes=[]; labels=[]
    def ring(x,y,r,z,width,count,label):
        a=np.arange(count)*2*pi/count
        points.extend(np.stack([x+r*np.cos(a),y+r*np.sin(a),np.full_like(a,z)],1))
        sizes.extend([[width,r*2*pi/count]]*count)
        labels.extend([label]*count)
    def cylinder(x,y,R,z,L,m,k,label):
        for h in range(k):
            ring(x,y,R,z+(h+.5)*L/k,L/k,m,label)
        nr=max(1,round(m/6))
        for i in range(nr):
            for t in (z,z+L):
                ring(x,y,R*(i+.5)/nr,t,R/nr,4*max(1,round((i+.5)*pi/2)),label)
    for i,(x,y) in enumerate(((3.45+offset,0),(0,3.45),(-3.45,0),(0,-3.45))):
        cylinder(x,y,.35,start,length,n,round(length*n/3),i)
    cylinder(0,0,1.4,-cap,cap,n*4,round(cap*n/2.2),4)
    if box:cylinder(0,0,box,-box,2*box,32,16,5)
    return np.array(points),np.array(sizes),np.eye(6)[labels,:5]
def bem(**params):
    p,s,b=panels(**params)
    # midpoint panels with analytic rectangular self integral per unit area
    u,v=s.T
    M=cdist(p,p)
    np.fill_diagonal(M,1/(2*np.arcsinh(v/u)/v+2*np.arcsinh(u/v)/u))
    np.reciprocal(M,out=M)
    return p,solve(M,b,assume_a='sym',check_finite=False)
@njit(parallel=True,cache=True)
def potential(x,p,q):
    val=np.empty((len(x),5))
    for i in prange(len(x)):
        a=b=c=d=e=0.
        for j in range(len(p)):
            rr=0.
            for k in range(3):rr+=(p[j,k]-x[i,k])**2
            h=1/sqrt(rr)
            a+=q[j,0]*h;b+=q[j,1]*h;c+=q[j,2]*h;d+=q[j,3]*h;e+=q[j,4]*h
        val[i,0]=a;val[i,1]=b;val[i,2]=c;val[i,3]=d;val[i,4]=e
    return val
def direct(x,p,q):
    u=x[:,None,:]-p[None,:,:]
    return np.einsum('ijk,jm->ikm',u/np.linalg.norm(u,axis=2)[:,:,None]**3,q)
def grid(p,q,step=.1):
    xy=np.arange(-round(2.9/step),round(2.9/step)+1)*step
    z=np.arange(.025,6.51,step)
    pts=np.stack(np.meshgrid(xy,xy,z,indexing='ij'),-1)
    V=potential(pts.reshape(-1,3),p,q).reshape(*pts.shape[:3],5)
    C=np.stack([spline_filter(V[...,i]) for i in range(5)],axis=-1)
    return (C,xy[0],step),V
@njit(cache=True)
def field(x,y,z,U,G):
    C,o,h=G
    w=np.empty((3,4));d=np.empty((3,4));ids=np.empty(3,np.int64)
    for k,t in enumerate(((x-o)/h,(y-o)/h,(z-.025)/h)):
        j=int(t);ids[k]=j-1;s=t-j;r=1-s
        w[k,0]=r**3/6;w[k,1]=(4-6*s*s+3*s**3)/6
        w[k,2]=(4-6*r*r+3*r**3)/6;w[k,3]=s**3/6
        d[k,0]=-r*r/2;d[k,1]=-2*s+1.5*s*s
        d[k,2]=2*r-1.5*r*r;d[k,3]=s*s/2
    a=b=c=0.
    for i in range(4):
        for j in range(4):
            v=dz=0.
            for k in range(4):
                s=0.
                for l in range(5):s+=C[ids[0]+i,ids[1]+j,ids[2]+k,l]*U[l]
                v+=w[2,k]*s;dz+=d[2,k]*s
            a-=d[0,i]*w[1,j]*v;b-=w[0,i]*d[1,j]*v;c-=w[0,i]*w[1,j]*dz
    return a/h,b/h,c/h
def load(key='nominal'):
    d=np.load(out/(key+'.npz'))
    return d['C'],float(d['o']),float(d['h'])
if __name__=='__main__':
    import csv
    test=np.array([[.01,0,z] for z in [.4,.8,1.2,2.,3.,4.]])
    rows=[]
    for name,kw in [('low',dict(n=6)),('medium',dict(n=8)),('nominal',dict(n=12)),('fine',dict(n=14)),('short',dict(n=8,length=10)),('shift',dict(n=8,start=-1)),('shell',dict(n=8,box=15)),('shell30',dict(n=8,box=30)),('offset',dict(n=8,offset=.03))]:
        p,q=bem(**kw)
        E=direct(test,p,q);K=-(E[:,0,:]@np.array([1,-1,1,-1,0]))/.01
        print(name,len(p),E[:,2,4].round(4),K.round(4),flush=True)
        for t,e,k in zip(test,E,K):rows.append((name,len(p),t[2],e[2,4],k))
        if name in ('nominal','medium','offset','fine','shell'):
            G,V=grid(p,q,.075 if name=='fine' else .1)
            np.savez(out/(name+'.npz'),C=G[0],o=G[1],h=G[2],p=p,q=q)
    with open(out/'bem.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['case','panels','z_mm','Ez_cap_per_mm','RF_curvature_mm-2']);wr.writerows(rows)

