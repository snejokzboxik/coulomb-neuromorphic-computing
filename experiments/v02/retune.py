from verify import *
rows=[]
for a in (2425.,2450.):
    x=steady(G,steps=256)[0][-1]
    y=dop(x,P,G,a,f,400,True)
    h=read(y[-40:]);v=(h[::2]-h[1::2]).mean(0)
    for t in [0,1]:
        for j in [0,1]:
            b=1+j/60
            pulse=dop(y[-2+t],P,G,a*b**1.7,f*b,60+j,True)
            tr=dop(pulse[-1],P,G,a,f,200,True)
            h=read(tr[-40:]);d=(h[::2]-h[1::2]).mean(0)*(-1)**(1+t)
            rows.append([a,t,j,np.linalg.norm(v),v@d/(v@v),np.linalg.norm(d-(-1)**j*v)/np.linalg.norm(v)])
            np.savez_compressed(out/f'hydro_{int(a)}_{t}_{j}.npz',ref=y[-40:],pulse=pulse,final=tr[-40:])
np.savetxt(out/'retune.csv',rows,delimiter=',',header='A,bit,extra,signal,projection,residual')

