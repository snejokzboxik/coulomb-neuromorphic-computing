import sys, unittest, json, re, csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
import model as m
from scale import hess
from dynamic import evolve

class PhysicalChecks(unittest.TestCase):
    def test_laplace(self):
        h=m.matrix(np.array([[.7,-.9],[.1,.2]]),[1.03,.2])
        dc=h-np.diag([2.1,2.1,0])
        np.testing.assert_allclose(dc.trace(axis1=1,axis2=2),0,atol=1e-14)
        np.testing.assert_allclose(dc,dc.swapaxes(1,2))

    def test_repulsion_and_length(self):
        self.assertAlmostEqual(2*m.k*m.Q**2/(m.m*m.w**2*m.L**3),1.)
        H=np.diag([1.6,1.6,1.])
        x=np.array([[0.,0.,.5],[0.,0.,-.5]])
        K=hess(x,H)
        self.assertTrue(np.linalg.eigvalsh(K).min()>0)
        np.testing.assert_allclose(K[:3,:3]+K[:3,3:],H)
        self.assertLess(K[2,5],0)
        out=m.run(np.zeros((1,2)),1.,0.,m.base(1),32,12)
        self.assertAlmostEqual(out[0,0],1.,places=10)

    def test_rf_symmetry_and_convergence(self):
        x=np.array([[1.,-1.],[-1.,1.]])
        z=[]
        for n in [32,64,128]:
            o=m.run(x,1.0317385918690605,.32,m.base(2),n,90)
            self.assertTrue(np.isfinite(o).all())
            self.assertTrue((o[:,1]*m.L>m.D).all() and (o[:,2]*m.L<m.R).all())
            self.assertAlmostEqual(o[0,0],o[1,0],places=9)
            z.append(o[0,0])
        self.assertLess(abs(z[2]-z[1]),.35*abs(z[1]-z[0]))
        self.assertAlmostEqual(z[2],.911360037,delta=.0001)

    def test_damping(self):
        x=np.array([[0.,0.,.15]])
        r,_,_=evolve(x,np.array([1.6,1.6,1.]),64,40,0,0.,0)
        self.assertLess(abs(r[-1,0,2]),1e-4)

    def test_inputs_and_archive(self):
        cfg=json.loads((ROOT/'configs/config.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(len(set(cfg['seeds'])),3)
        for task in ['xor','rings','moons','and','or']:
            d=np.load(ROOT/f'data/pilot/raw/{task}.npz')
            rows=[]
            for n,s,u,v in zip(cfg['split'],cfg['seeds'],'XVT','ytb'):
                x,y=m.dataset(task,n,s)
                np.testing.assert_allclose(d[u],x,atol=1e-12)
                np.testing.assert_array_equal(d[v],y)
                rows.extend(map(tuple,x))
            self.assertEqual(len(rows),len(set(rows)))
            self.assertTrue(np.isfinite(d['o']).all())

    def test_links(self):
        for folder in ['.','docs','reports','literature','data','notebooks']:
            for p in (ROOT/folder).glob('*.md'):
                for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
                    if not target.startswith(('http','#')):
                        self.assertTrue((p.parent/target.split('#')[0]).exists(),(p,target))
if __name__=='__main__':unittest.main()

