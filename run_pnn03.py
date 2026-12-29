"""Reproduce V0.3 in an isolated, resumable workspace. Never replace the archive."""
from pathlib import Path
import sys,hashlib,subprocess,os,json,shutil,re

root=Path(__file__).resolve().parent
steps={'audit':'check03','map':'map_pnn','screen':'screen','confirm':'confirm',
       'probe':'probe protocols stress','search':'search','replicate':'replicate',
       'mechanics':'mechanics','readout':'readout','calibrate':'calibrate',
       'sensitivity':'sensitivity','ablate':'ablate','digits':'digits',
       'adapt':'adapt','devices':'robust_fit','links':'links','fast':'fast_edge','stats':'stats_pnn','plots':'figures'}
def run():
    if len(sys.argv)<2 or not re.fullmatch('[A-Za-z0-9_-]+',sys.argv[1]):
        raise SystemExit('python run_pnn03.py RUN_ID [all|'+ '|'.join(steps)+']')
    todo=sys.argv[2:] or ['all']
    if todo==['all']:todo=list(steps)
    if any(k not in steps for k in todo):raise SystemExit('Unknown stage')
    dest=root/'runs'/sys.argv[1]
    inputs=[p for folder in ['src/v02','experiments/v02','experiments/v03'] for p in (root/folder).glob('*.py')]
    inputs+=[root/k for k in ['configs/v03/pnn.json','data/v02/nominal.npz','data/three/pnn.csv']]
    hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    hashes['environment']=subprocess.check_output([sys.executable,'-m','pip','freeze']).decode()
    manifest=dest/'pnn03_manifest.json'
    if dest.exists():
        if not manifest.exists() or json.loads(manifest.read_text())!=hashes:
            raise SystemExit('Choose another run ID. No matching manifest.')
    else:
        dest.mkdir(parents=True)
        manifest.write_text(json.dumps(hashes,indent=2))
    for p in inputs:
        target=dest/p.relative_to(root)
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(p,target)
    for folder in ['data/v03','figures/v03']:(dest/folder).mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for k in todo:
        script,*args=steps[k].split()
        print(k,flush=True)
        subprocess.run([sys.executable,'-X','utf8','experiments/v03/'+script+'.py',*args],
                       cwd=dest,env=env,check=True)
    print('Complete',dest.name)
if __name__=='__main__':run()
