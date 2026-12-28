from probe import *
def chosen(task,m):
    with (OUT/'shortlist.csv').open() as f:
        r=min((x for x in csv.DictReader(f) if x['task']==task and x['method']==m),key=lambda x:float(x['holdout']))
    return tuple(float(r[k]) for k in 'A f dc ga gd'.split())+(int(r['L']),int(r['mask']))
def run(job):
    task,i=job
    par=chosen(task,'random' if task=='xor' else 'de')
    a,f,d,g,b,L,m=par
    variants={'learned':par,'mask_off':(*par[:6],0),'nominal_field':(2500,80,260,g,b,L,m),
              'nominal_gain':(a,f,d,125,8,L,m),'RF_only':(a,f,d,g,0.,L,m),
              'cap_only':(a,f,d,0.,b,L,m),'round':(round(a,-1),round(f),round(d),round(g),round(b),L,m)}
    rows=[]
    for k,p in variants.items():
        rows.append(dict(task=task,seed=i,method=k,**trial(2,task,i,p,final=True)))
    for k,kw in [('refined',dict(steps=144)),('single',{}),('four',{}),('reset',dict(wash=10)),
                 ('charge_retrained',dict(variant='charge',factor=.01,device=670000+i)),
                 ('size_retrained',dict(variant='diam',factor=.01,device=680000+i))]:
        n={'single':1,'four':4}.get(k,2)
        rows.append(dict(task=task,seed=i,method=k,**trial(n,task,i,par,final=True,**kw)))
    return rows
if __name__=='__main__':
    choices.update(xor=chosen('xor','random'),rings=chosen('rings','de'))
    jobs('replicate',[(t,i) for i in range(800,830) for t in choices],run)
    jobs('stress_opt',[(t,i) for i in range(800,820) for t in choices],stress)

