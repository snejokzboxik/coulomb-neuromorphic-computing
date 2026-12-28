"""Isolated V0.2 reproduction. Never write to published data from this runner."""
import sys,os,shutil,json,subprocess,re,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
if __name__=='__main__':
    if len(sys.argv)<2 or not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*',sys.argv[1]):
        raise SystemExit('python run_v02.py RUN_ID [field|map|phase|memory|training|scaling|results|all|check|extensions]')
    part=sys.argv[2] if len(sys.argv)>2 else 'all'
    cfg=R/'configs/v02.json'
    spec=json.loads(cfg.read_text())
    stages=spec['stages']
    if part=='extensions':
        stages[part]=['pnn_extended','snn_excitable','audit_pulses','audit_snn40','audit_atlas','audit_snn50','audit_onn','audit_boundary']
    if part not in list(stages)+['all','check']:raise ValueError(part)
    root=R/'runs'/sys.argv[1]
    root.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='8',MPLBACKEND='Agg',PYTHONPATH=str(root/'src/v02'))
    for d in ('src/v02','experiments/v02'):
        shutil.copytree(R/d,root/d,ignore=shutil.ignore_patterns('__pycache__'))
    out=root/'data/v02'
    out.mkdir(parents=True)
    shutil.copy2(cfg,root/'config.json')
    if part in ['results','check']:
        shutil.copytree(R/'data/v02',out,dirs_exist_ok=True)
    elif part=='extensions':
        shutil.copy2(R/'data/v02/nominal.npz',out/'nominal.npz')
    elif part not in ('all','field'):
        # Resolve dependencies from fresh field solutions.
        stages[part]=stages['field']+stages[part]
        if part in ('phase','memory'):stages[part].insert(2,'stability')
    (root/'environment.txt').write_bytes(subprocess.check_output([sys.executable,'-m','pip','freeze']))
    (root/'python.txt').write_text(sys.version.split()[0])
    (root/'sources.json').write_text(json.dumps({p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*.py')},indent=2))
    names=sum(stages.values(),[]) if part=='all' else (['summary','plots'] if part=='check' else stages[part])
    for name in names:
        script=root/('src' if name=='field' else 'experiments')/'v02'/f'{name}.py'
        print(name,flush=True)
        with (root/(name+'.log')).open('w',encoding='utf8') as fp:
            args = []
            if name == 'audit_atlas':
                shutil.copy2(R/'data/audit_v02/candidates.csv',out/'candidates.csv')
                args = [str(out/'candidates.csv')]
            if name == 'audit_boundary':
                args = [str(out/'boundary.csv')]
            subprocess.run([sys.executable,'-X','utf8',str(script),*args],cwd=root,env=env,stdout=fp,check=True)
        if name=='verify':shutil.copy2(root/'verify.log',out/'hydro.txt')
    if part in ('all','results','check'):
        for p in out.glob('summary*.csv'):
            if p.read_text()!= (R/'data/v02'/p.name).read_text():
                print('Review numeric or formatting differences in',p.name)
        assert len(list((root/'figures/v02').glob('*.png')))==13
    print('Completed',part,'in',root.name)

