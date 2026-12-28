"""Reproduce the tagged simulation in a new workspace, retaining provenance."""
import json, os, platform, subprocess, sys, re, shutil, hashlib
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
def main():
    name = sys.argv[1] if len(sys.argv)>1 else datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]*',name):
        raise SystemExit('Use a simple run ID')
    out = ROOT/'runs'/name
    out.mkdir(parents=True, exist_ok=False)
    for sub in ('raw','data','fig'):
        (out/sub).mkdir()
    cfg = ROOT/'configs/config.json'
    shutil.copy2(cfg, out/'config.json')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg',
               PYTHONPATH=os.pathsep.join(str(ROOT/d) for d in ['src','experiments']))
    def save(cmd, path):
        (out/path).write_bytes(subprocess.check_output(cmd, cwd=ROOT))
    save([sys.executable,'-m','pip','freeze'],'environment.txt')
    (out/'python.txt').write_text(platform.python_version())
    scripts = [ROOT/'run.py'] + [f for d in ('src','benchmarks','experiments','tests') for f in (ROOT/d).glob('*.py')]
    (out/'sources.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts},indent=2))
    sys.path.insert(0,str(ROOT/'src'))
    import model as m
    c=json.loads(cfg.read_text(encoding='utf-8-sig'))
    expected=[c[k] for k in 'diameter_m density_kg_m3 charge_C eta_Pa_s frequency_Hz R_m omega_s input_gain threshold_L initial bounds'.split()]
    if [m.D,m.rho,m.Q,m.eta,m.f,m.R,m.w,m.B,m.cut,m.init,list(map(list,m.bounds))]!=expected:
        raise ValueError('Pilot parameters do not match the model')
    for stage, log in [('bench','training'),('scale','geometry'),('validate','check'),
                       ('dynamic','dynamic'),('switch','switchcheck'),('extra','extra'),
                       ('transfer','transfer'),('controls','controls'),('refine','refine'),
                       ('audit','audit'),('figures','plot'),('render','render')]:
        script=next(p for p in scripts if p.stem==stage)
        print(stage,flush=True)
        with (out/'data'/f'{log}.txt').open('w',encoding='utf8') as fp:
            subprocess.run([sys.executable,'-X','utf8',str(script)],cwd=out,env=env,stdout=fp,check=True)
    subprocess.run([sys.executable,str(ROOT/'tests/compare.py'),str(out)],check=True)
if __name__=='__main__':
    main()

