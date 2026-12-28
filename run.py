import subprocess,sys,os,json,pathlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ['OPENBLAS_NUM_THREADS']='1'
for d in ['data','raw','fig']:Path(d).mkdir(exist_ok=True)
import model as M
c=json.loads(Path('config.json').read_text(encoding='utf-8-sig'))
assert [M.D,M.rho,M.Q,M.eta,M.f,M.R,M.w,M.B,M.cut]==list(c.values())[:9]
assert M.init==c['initial'] and [list(x) for x in M.bounds]==c['bounds']
for stage,log in [('bench','training'),('scale','geometry'),('validate','check'),('dynamic','dynamic'),('switch','switchcheck'),('extra','extra'),('transfer','transfer'),('controls','controls'),('refine','refine'),('audit','audit'),('figures','plot'),('render','render')]:
 print(stage,flush=True)
 with open('data/'+log+'.txt','w',encoding='utf8') as out:
  subprocess.run([sys.executable,'-X','utf8',stage+'.py'],stdout=out,check=True)
