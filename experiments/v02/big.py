from memory import *
def job(args):
    n,seed=args
    p=particles(n);x=initial(n,center(G,p,285.))
    st=[];Z=[];lab=[]
    for j,u in enumerate(aligned(100+seed,(420,180,260))):
        y,s=response(G,p,np.r_[np.zeros(80),u],start=x,steps=48,mode='both',A=3400.,dc=285.)
        st.append(s)
        if s[0]:return args+[s[0],s[1]]+[np.nan]*10
        # read 8 fixed labels evenly sampled in initial radial ordering
        z=y[180:,np.linspace(0,n-1,8,dtype=int),:3].reshape(len(u)-100,24)
        Z.append(z);lab.append(targets(u))
        if seed==0:np.savez_compressed(out/f'large{n}_{j}.npz',sample=y[-1],signal=z,stats=s)
    return args+[0,min(a[1] for a in st),min(a[2] for a in st),max(a[4] for a in st),scales(Z[0]),*score(predict(Z,lab)[0],lab[-1])[:7]]
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool,open(out/'big.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('N seed status periods min_mm radius PR MC IPC2 XOR parity N2 N5 N10'.split())
        for row in pool.map(job,[[n,i] for n in [8,64,128,256,512] for i in range(3)]):
            w.writerow(row);fp.flush()

