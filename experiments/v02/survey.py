from motion import *
from scipy.stats import qmc
import csv
from concurrent.futures import ThreadPoolExecutor
G=load()
def simulate(par):
    n,d,ne,f,A,dc,drag=par
    n=int(n);P=particles(n,d,ne)
    x=initial(n,center(G,P,dc));x[0,0]+=.04
    y,s=evolve(G,P,x,drive(120,A,f,dc),f,64,int(drag),samples=4)
    a=y[-160:,:,:3];stro=a[3::4]
    amp=np.sqrt(np.mean(np.sum(a[:,:,:2]**2,axis=2)))
    err=[np.sqrt(np.mean((stro[j:]-stro[:-j])**2)) for j in (1,2,4)]
    typ='exit' if s[0]==1 else 'contact' if s[0]==2 else 'T' if err[0]<1e-4 else '2T' if err[1]<1e-4 else '4T' if err[2]<1e-4 else 'unresolved'
    return [*par,*s[:6],amp,*err,typ],stro
def save(key,pars):
    with ThreadPoolExecutor(7) as pool:R=list(pool.map(simulate,pars))
    from collections import Counter
    print(key,Counter(row[-1] for row,x in R),flush=True)
    with open(out/(key+'.csv'),'w',newline='') as fp:
        w=csv.writer(fp);w.writerow('N d_um ne Hz peak_V dc_V drag status periods min_mm speed_m_s max_r_mm min_z_mm rms_xy_mm dT d2T d4T regime'.split())
        w.writerows(row for row,x in R)
    np.savez_compressed(out/(key+'_strobes.npz'),**{'s%d'%i:x for i,(row,x) in enumerate(R)})
    return R
if __name__=='__main__':
    grid=[[n,40.,80000.,float(f),float(A),260.,1] for n in [1,2,8] for f in range(40,151,5) for A in range(500,4001,125)]
    simulate(grid[0]);r=save('regimes',grid)
    extra=[]
    for i,(p,q) in enumerate(zip(grid,grid[1:])):
        if p[3]==q[3] and r[i][0][-1]!=r[i+1][0][-1]:
            for h in [.25,.5,.75]:extra.append(p[:4]+[p[4]+125*h]+p[5:])
    save('edges',extra)
    pars=[]
    for n,d,q,f,A,v in qmc.LatinHypercube(6,seed=728).random(640):
        d=[20,30,40,50,60,75,100][int(7*d)]
        ne=(20000+80000*q)*(d/40)**2
        pars.append([[1,2,4,8,16][int(5*n)],d,ne,40+110*f,500+3500*A,100+200*v,1])
    save('lhs',pars)
    from scipy.stats import spearmanr
    from summary import write,read
    L=read('lhs')
    write('sensitivity',['key','spearman'],[[k,spearmanr([float(r[k]) for r in L],[r['status']=='0.0' for r in L]).statistic] for k in ['N','d_um','ne','Hz','peak_V','dc_V']])
