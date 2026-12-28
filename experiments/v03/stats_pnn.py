from base import *
from scipy.stats import t,ttest_1samp
def read(k):
    with (OUT/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def holm(rows):
    mx=0.
    for j,row in enumerate(sorted(rows,key=lambda x:x['p'])):
        mx=max(mx,row['p']*(len(rows)-j))
        row['holm']=min(1.,mx)
    return rows
def summary(x,y):
    diff=np.asarray(x)-np.asarray(y)
    std=diff.std(ddof=1)
    n=len(diff)
    m=diff.mean()
    ci=t.ppf(.975,n-1)*std/np.sqrt(n)
    return dict(n=n,gain=m,lo=m-ci,hi=m+ci,dz=m/std if std else 'NA',
                p=ttest_1samp(diff,0).pvalue if std else 1.)
def main():
    r=read('confirm')
    assert len(r)==6510, len(r)
    failed=[x for x in r if int(x['status'])]
    print('Failed',len(failed))
    out=[];compare=[]
    for n in CFG['counts']:
        for task in CFG['tasks']:
            b=[x for x in r if x['N']==str(n) and x['task']==task]
            models=list(dict.fromkeys(x['model'] for x in b))
            row=dict(N=n,task=task)
            v={}
            for m in models:
                g=sorted([x for x in b if x['model']==m],key=lambda x:int(x['seed']))
                assert len(g)==30
                if task=='regression':assert not any(int(x['status']) for x in g)
                v[m]=[float(x['test']) if not int(x['status']) else 1. for x in g]
                row[m]=np.mean(v[m])
            for m in ('linear','polynomial','mlp'):
                row.setdefault(m,'')
            out.append(row)
            compare.append(dict(N=n,task=task,**summary(v['gain'],v['joint'])))
    csvout('scores',out)
    csvout('paired',holm(compare))
    r=read('ablate')
    rows=[]
    for task in ('xor','rings'):
        def arr(m):return [float(x['test']) for x in r if x['task']==task and x['model']==m]
        for m in ['best_gain','disconnected','tangent','tangent_half','tangent_readout']:
            x=arr(m);y=arr('learned')
            rows.append(dict(task=task,model=m,control=np.mean(x),learned=np.mean(y),**summary(x,y)))
    csvout('paired_ablate',holm(rows))
if __name__=='__main__':main()
