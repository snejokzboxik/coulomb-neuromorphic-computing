from base import *
def run(job):
    n,d,ne,a,f,dc,seed=job
    p=particles(n,d,ne)
    x=initial(n,center(G,p,dc),seed)
    S=drive(150,a,f,dc)
    y,s=evolve(G,p,x,S,f,64,samples=8)
    row=dict(N=n,d=d,ne=ne,A=a,f=f,dc=dc,seed=seed,status=int(s[0]),cycles=s[1],min_mm=s[2],radius=s[4],bottom=s[5])
    if s[0]:
        return [dict(row,mode='exit' if s[0]==1 else 'contact',rmsT=-1.,rms2T=-1.,settle=-1,half=-1.)]
    z=y[7::8,:,:3]
    def dist(k):return np.sqrt(np.mean((z[-32:]-z[-32-k:-k])**2))
    t,b=dist(1),dist(2)
    mode='T' if t<.0001 else '2T' if b<.0001 else 'other'
    idx=np.flatnonzero(np.linalg.norm(z-z[-1],axis=(1,2))>.001)
    h=y[-256:,:,:3]
    half=np.sqrt(np.mean(abs(np.fft.rfft(h,axis=0)[16]/128)**2))
    return [dict(row,mode=mode,rmsT=t,rms2T=b,settle=int(idx[-1]+1) if len(idx) else 0,half=half)]
if __name__=='__main__':
    a=[]
    for n in CFG['counts']:
        for u,v,w,r,t in qmc.LatinHypercube(5,seed=830+n).random(160):
            d=[30,40,50,60][int(4*r)]
            a.append((n,d,(55000+35000*t)*(d/40)**2,500+3500*u,40+110*v,100+200*w,13))
        a.extend((n,40,80000,float(A),float(f),260.,13) for A in range(500,4001,250) for f in range(40,151,10))
    r=jobs('map',a,run)
    extra=[]
    for x,y in zip(r,r[1:]):
        if x['ne']==y['ne']==80000 and x['N']==y['N'] and x['A']==y['A'] and x['mode']!=y['mode']:
            extra.extend((x['N'],40,80000,x['A'],x['f']+df,260.,13) for df in (2.5,5,7.5))
    jobs('edges',extra,run)

