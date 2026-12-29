"""Rebuild archived panels and run existing checks entirely in a scratch copy."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def smoke(work):
    for name in ('src', 'experiments', 'benchmarks', 'configs', 'data'):
        shutil.copytree(ROOT/name, work/name, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('run_v02.py', 'run_pnn03.py', 'run_prc04.py', 'run.py'):
        shutil.copy2(ROOT/name, work/name)
    env = dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join(str(work/k) for k in ('src','experiments')))

    def run(*args, cwd=work):
        subprocess.run([sys.executable, '-X', 'utf8', *args], cwd=cwd, env=env, check=True)

    pilot = work/'demo'
    (pilot/'fig').mkdir(parents=True)
    shutil.copytree(work/'data/pilot/raw', pilot/'raw')
    shutil.copytree(work/'data/pilot/processed', pilot/'data')
    run(work/'experiments/figures.py', cwd=pilot)
    run('run_v02.py', 'review02', 'check')
    run('experiments/v02/audit_plot.py')
    run('experiments/v02/fem_plot.py')
    run('-c', "import sys; sys.path.insert(0,'experiments/v02'); import pnn_extended; pnn_extended.make_figure()")
    run('experiments/v02/pnn_deep_opt.py','--replot')
    run('experiments/v02/three_plot.py', 'data/three', 'figures/three')
    run('run_pnn03.py', 'review03', 'audit')
    (work/'figures/v03').mkdir(exist_ok=True)
    run('experiments/v03/figures.py')
    (work/'figures/v04').mkdir(exist_ok=True)
    # Original platform ranking was withdrawn. Plot the seven data panels
    # against corrected tables in the disposable working copy.
    run('-c', "import sys; sys.path.insert(0,'experiments/v04'); import figures04 as f; "
        "f.DATA=f.ROOT/'data/review'; f.main()")
    (work/'figures/v04_exp').mkdir(exist_ok=True)
    run('experiments/v04_exp/make_exp_figures.py')
    for folder, count in [('demo/fig',10), ('runs/review02/figures/v02',13),
                          ('figures/audit_v02',1), ('figures/v02',3), ('figures',1), ('figures/v03',5), ('figures/v04',7), ('figures/v04_exp',4)]:
        paths = list((work/folder).glob('*.png'))
        assert len(paths) == count, (folder, paths)
        for path in paths:
            assert path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'), path
        print(folder, count, 'PNG verified')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        smoke(Path(tmp))
