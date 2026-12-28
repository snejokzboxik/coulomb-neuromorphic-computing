from field import *
import csv
from scipy.stats import t
from collections import defaultdict
def read(name):
    with open(out/(name+'.csv')) as f:return list(csv.DictReader(f))
def write(name,fields,rows):
    with open(out/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def stats(values):
    x=np.array(values,float);x=x[np.isfinite(x)]
    if len(x)==0:return [0,np.nan,np.nan,np.nan]
    d=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
    return [len(x),x.mean(),x.mean()-d,x.mean()+d]
def group(rows,keys,measures):
    g=defaultdict(list)
    for r in rows:
        for m in measures:g[tuple([r[k] for k in keys]+[m])].append(r[m])
    return [[*k,*stats(v)] for k,v in g.items()]
if __name__=='__main__':
    tail='metric n mean low high'.split()
    for files,keys,measures in [(['memory','large','channels'],'N peak mode steps noise_um readout','MC IPC2 XOR parity N2 N5 N10 PR'),(['tasks'],'task model metric','score'),(['robust'],'key level','N10_frozen N10_refit MC_frozen MC_refit XOR_frozen XOR_refit'),(['linear'],'N','MC IPC2 XOR parity N2 N5 N10')]:
        r=sum([read(f) for f in files],[])
        write('summary_'+files[0],keys.split()+(['quantity']+tail[1:] if files[0]=='tasks' else tail),group(r,keys.split(),measures.split()))
    data=[]
    for name in ('AND','OR','XOR','rings','moons','spirals','sectors','regression'):
        values=[]
        for seed in range(5):
            r=[j for j in read('training') if j['task']==name and int(j['seed'])==seed]
            b,tuned,pol,mlp=[float(j['test_error']) for j in (r[0],next(a for a in r if a['selected']=='1'),r[-2],r[-1])]
            values.append([b,tuned,b-tuned,pol,mlp])
        for tag,vs in zip(['fixed','tuned','gain','poly','mlp'],np.array(values).T):
            data.append([name,tag,*stats(vs)])
    write('summary_train',['task','model','n','mean','low','high'],data)


