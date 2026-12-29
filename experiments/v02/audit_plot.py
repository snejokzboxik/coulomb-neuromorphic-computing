"""Display archived trials without rerunning the reservoir."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
with (root/'data/audit_v02/memory.csv').open() as fp:
    rows = list(csv.DictReader(fp))
fig, ax = plt.subplots(figsize=(6, 2.45), layout='constrained')
labels = ['24 coordinates', '6 principal components', 'Digital delay']
for i, mode in enumerate(['coords', 'coords6', 'delay']):
    group = [r for r in rows if r['readout']==mode and (mode=='delay' or r['N']=='8')]
    assert len(group)==5
    ax.scatter([float(r['MC']) for r in group], [i+.055*(j-2) for j in range(5)],
               color=['#164c77','#ba501c','#187666'][i])
ax.set(yticks=range(3), yticklabels=labels, xlabel='Linear memory capacity (lags 1–10)', xlim=(0,7))
ax.invert_yaxis()
ax.spines[['top','right']].set_visible(False)
path = root/'figures/audit_v02/memory.png'
path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(path,dpi=200)
