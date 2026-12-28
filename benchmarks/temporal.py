"""Provisional temporal smoke test, not a frozen benchmark suite."""
from pathlib import Path
import json,sys,subprocess,shutil
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from reservoir import trajectory,targets,readout
from model import f

def experiment():
    out=root/'runs'/'temporal-example'
    out.mkdir(parents=True,exist_ok=False)
    config=root/'configs/reservoir.json'
    shutil.copy2(config,out/'config.json')
    (out/'environment.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (out/'python.txt').write_text(sys.version.split()[0])
    c=json.loads(config.read_text())
    rng=np.random.default_rng(c['esn_seed'])
    W=rng.normal(size=(6,6))
    W*=.8/max(abs(np.linalg.eigvals(W)))
    win=rng.normal(size=6)
    bias=rng.normal(size=6)*.2
    def esn(u):
        H=np.zeros((len(u),6))
        for i,s in enumerate(u):
            H[i]=np.tanh(W@H[i-1]+win*s+bias)
        return H
    lag=c['max_lag']
    wash=c['washout']
    assert wash>=lag>=3 and len(set(c['seeds']))==3
    results={'seconds_per_symbol':c['periods']/f,'models':{}}
    for kind in ('memory','forecast'):
        models={'pair':[],'esn6':[],'instant':[]}
        Y=[]
        for j,(seed,n) in enumerate(zip(c['seeds'],c['lengths'])):
            rng=np.random.default_rng(seed)
            u=rng.uniform(-1,1,n+wash+1)
            if kind=='forecast':
                for i in range(2,len(u)):
                    u[i]=.8*u[i-1]-.3*u[i-2]+.15*u[i]
                y=u[1:,None]
            else:
                y=targets(u[:-1],lag)
            u=u[:-1]
            states,lo,hi=trajectory(u,*[c[k] for k in ['a','c','gain','periods','steps']])
            X={'pair':states,'esn6':esn(u),'instant':u[:,None]}
            np.savez(out/f'{kind}_{j}.npz',u=u,target=y,min_r=lo,max_r=hi,**X)
            for model,values in X.items():
                models[model].append(values[wash:])
            Y.append(y[wash:])
        for name,seq in models.items():
            pred,choices=readout(*seq,Y,c['ridge'])
            y=Y[-1]
            r2=1-((pred-y)**2).mean(0)/y.var(0)
            metrics=results['models'].setdefault(name,{})
            np.savez(out/f'{kind}_{name}.npz',pred=pred,choices=choices,r2=r2)
            if kind=='memory':
                metrics.update(linear_MC=float(r2[:lag].clip(0).sum()),
                    truncated_IPC2=float(r2[lag:2*lag+1].clip(0).sum()),
                    delayed_XOR=float(((pred[:,-3]>.5)==y[:,-3]).mean()),
                    parity3=float(((pred[:,-2]>.5)==y[:,-2]).mean()),
                    NARMA10_NRMSE=float(np.sqrt(1-r2[-1])))
            else:
                metrics['AR2_NRMSE']=float(np.sqrt(1-r2[0]))
    print(json.dumps(results,indent=2))
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':experiment()

