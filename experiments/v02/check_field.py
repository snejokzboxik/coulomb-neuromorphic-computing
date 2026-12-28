from field import *
import csv
rng=np.random.default_rng(14)
X=rng.uniform([-.9,-.9,.5],[.9,.9,3.5],(100,3))
rf=np.array([1.,-1.,1.,-1.,0])
rows=[]
for name in ('medium','nominal','fine','shell','offset'):
    data=np.load(out/(name+'.npz'));p,q=data['p'],data['q']
    G=load(name)
    for channel,U in [('RF',rf),('cap',np.eye(5)[4]),('dipole',np.array([1.,0,-1,0,0]))]:
        ex=direct(X,p,q)@U
        spline=np.array([field(*x,U,G) for x in X])
        err=np.linalg.norm(spline-ex,axis=1)
        h=1e-5
        fd=np.array([((potential(X-h*v,p,q)-potential(X+h*v,p,q))@U)/(2*h) for v in np.eye(3)]).T
        rows.append([name,channel,np.mean(err),max(err),np.max(abs(fd-ex))])
    if name=='nominal':
        phi=np.arange(256)*2*pi/256
        harmonics=[]
        for z in [.6,1.74,3.]:
            for r in [.25,.75,1.5,2.25]:
                V=potential(np.stack([r*np.cos(phi),r*np.sin(phi),z+0*phi],axis=1),p,q)@rf
                c=abs(np.fft.rfft(V))/128
                harmonics.append([z,r,c[2],c[6]/c[2],c[10]/c[2],c[2]/(r/3.1)**2])
        np.savetxt(out/'harmonics.csv',harmonics,delimiter=',',header='z_mm,r_mm,c2,c6_over_c2,c10_over_c2,c2_over_hyperbolic')
        # fixed boundary charges, independently refined potential interpolation
        for step in [.15,.075]:
            G,V=grid(p,q,step)
            ex=direct(X,p,q)@rf
            err=np.linalg.norm(np.array([field(*x,rf,G) for x in X])-ex,axis=1)
            rows.append([str(step),'RF',err.mean(),err.max(),''])
with open(out/'interpolation.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['case','channel','mean_err_per_mm','max_err_per_mm','max_fd_err']);w.writerows(rows)

