"""Compare all numeric files by values and all text files by normalized lines."""
from pathlib import Path
import sys, json, numpy as np

def equal(a,b):
    if a.suffix=='.npz':
        with np.load(a) as x,np.load(b) as y:
            return sorted(x.files)==sorted(y.files) and all(np.array_equal(x[k],y[k],equal_nan=True) for k in x)
    if a.suffix=='.npy':
        return np.array_equal(np.load(a),np.load(b),equal_nan=True)
    def lines(p):
        return p.read_text(encoding='utf-8-sig').strip().splitlines()
    return lines(a)==lines(b)

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    run=Path(sys.argv[1])
    result={}
    for folder,source in [('raw','raw'),('processed','data')]:
        files=sorted((root/'data/pilot'/folder).iterdir())
        different=[p.name for p in files if not equal(p,run/source/p.name)]
        result[folder]=dict(total=len(files),different=different)
    print(json.dumps(result,indent=2))
    (run/'archive_check.json').write_text(json.dumps(result,indent=2))

