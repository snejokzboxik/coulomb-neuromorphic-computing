from responses import *
from summary import write,read
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import spearmanr
G=load()
def pulse(job):
    n,amp,delay=job
    P=particles(n);x=initial(n,center(G,P,260))
    S=drive(300,2500)
    S[150,0]+=amp
    if delay:S[150+delay,0]+=amp
    y,s=evolve(G,P,x,S,80.,64)
    d=np.linalg.norm(y[150:,:,:3]-y[149,:,:3],axis=2)
    return job+[s[0],np.max(d)*1000,np.argmax(d.max(1))+1,np.max(d[-1])*1000]
def modulation(job):
    mode,amp,period=job
    t=np.arange(400)/period
    u=np.sin(2*pi*t)
    if mode=='step':u=np.sign(u)
    if mode=='ramp':u=2*(t%1)-1
    if mode=='impulse':u=(t%1<.1)*1.
    S=schedule(u,mode=('quad' if mode=='am' else 'phase' if mode=='phase' else 'fm'),gain=amp)
    y,s=evolve(G,particles(8),initial(8,center(G,particles(8),260)),S,80.,64,samples=4)
    return job+[s[0],*s[2:6],np.std(features(y[800:])['width'])]
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:
        jobs=[[n,amp,delay] for n in [1,2,8] for amp in range(0,1501,100) for delay in [0,1,2,4,8,16]]
        write('pulse','N deltaA delay status peak_um peak_T end_um'.split(),list(pool.map(pulse,jobs)))
        jobs=[[m,h,k] for m in ['step','ramp','impulse','am','phase','fm'] for h in [.25,1,2] for k in [8,20,60]]
        write('modulation','mode gain period status min_mm speed rmax zmin width_std_mm'.split(),list(pool.map(modulation,jobs)))
    L=read('lhs')
    write('sensitivity',['key','spearman'],[[k,spearmanr([float(r[k]) for r in L],[r['status']=='0.0' for r in L]).statistic] for k in ['N','d_um','ne','Hz','peak_V','dc_V']])
    r=read('transfer')
    rows=[]
    for temp in ['0','296']:
        for init in ['new','same']:
            for k in ['shape','match_center','sorted','centered']:
                def vec(tag):return np.array([float(i['MC']) for i in r if i['init']==init and i['temp']==temp and i['readout']==tag])
                d=vec(k)-vec('labels')
                ci=np.percentile(np.random.default_rng(71).choice(d,(20000,len(d))).mean(1),[2.5,97.5])
                rows.append([temp,init,k,len(d),d.mean(),*ci])
    write('paired','temp init readout seeds gain low high'.split(),rows)

