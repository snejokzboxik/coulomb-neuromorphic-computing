"""Compare model outputs without overwriting the archived reference."""
import csv, json, sys
from pathlib import Path
import numpy as np
ref=Path(__file__).resolve().parents[1]/'data/pilot'
run=Path(sys.argv[1])
def table(p):
    with p.open(encoding='utf-8-sig') as f:
        return {(r['task'],r['model']):float(r['acc']) for r in csv.DictReader(f)}
a=table(ref/'processed/bench.csv')
b=table(run/'data/bench.csv')
assert a.keys()==b.keys()
diff={str(k):round(b[k]-a[k],8) for k in a if b[k]!=a[k]}
checks={'accuracy_changes':diff,'tasks':{}}
for task in ['xor','rings','and','or','moons']:
    x=np.load(ref/'raw'/f'{task}.npz')
    y=np.load(run/'raw'/f'{task}.npz')
    for key in ('X','V','T','y','t','b'):
        np.testing.assert_allclose(x[key],y[key],atol=1e-12,rtol=1e-12)
    assert np.isfinite(y['o']).all()
    checks['tasks'][task]={'max_delta_z_over_L':float(abs(x['o'][:,0]-y['o'][:,0]).max()),
        'min_distance_over_L':float(y['o'][:,1].min()),'max_radius_over_L':float(y['o'][:,2].max())}
checks['max_floquet_delta']=float(np.max(abs(np.loadtxt(ref/'processed/floquet.txt')[:,4]-np.loadtxt(run/'data/floquet.txt')[:,4])))
checks['plots']=len(list((run/'fig').glob('*.png')))
(run/'comparison.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
assert checks['plots']==10 and checks['max_floquet_delta']<1e-4
assert all(abs(b[t,'RF']-a[t,'RF'])<=.01 for t in ['xor','rings','and','or','moons'])

