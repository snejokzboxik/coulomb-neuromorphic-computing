import unittest,sys,json,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src/v02'),str(ROOT/'experiments/v02')]
from responses import field,load,particles,initial,drive,evolve,center,pi
from memory import predict,targets,aligned
from summary import read

class VerticalModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=load()
    def test_source_geometry_and_units(self):
        c=json.loads((ROOT/'configs/v02.json').read_text())
        g=c['geometry_mm']
        self.assertAlmostEqual(g['axis_to_rod']-g['rod_radius'],3.1)
        p=particles()[0]
        self.assertAlmostEqual(p[0]*1e12,73.7227076,places=5)
        self.assertAlmostEqual(p[1]/p[0]*1e4,1.7386,delta=.002)
        self.assertAlmostEqual(self.g[2],c['field']['spacing_mm'])
    def test_field(self):
        rf=np.array([1.,-1.,1.,-1.,0.])
        E=lambda x,y:np.array(field(x,y,1.74,rf,self.g))
        self.assertLess(np.linalg.norm(E(0.,0.)),1e-8)
        self.assertLess(E(.1,0.)[0],0.)
        self.assertAlmostEqual(E(.1,0.)[0],-E(0.,.1)[1],places=7)
        self.assertGreater(field(0.,0.,1.74,np.eye(5)[4],self.g)[2],0)
    def test_phase_and_guard(self):
        P=particles(2)
        x=initial(2,center(self.g,P,260))
        S=drive(12,2500.)
        S[:4,1]=100
        y,s=evolve(self.g,P,x,S,80.,64)
        self.assertEqual(s[0],0)
        self.assertAlmostEqual(s[-1],2*pi*13,places=8)
        self.assertGreater(s[2],.04)
        x[0]=x[1]
        self.assertEqual(evolve(self.g,P,x,S,80.,64)[1][0],2)
        x[0,2]=.01
        self.assertEqual(evolve(self.g,P,x,S,80.,64)[1][0],1)
    def test_causal_scoring(self):
        seq=aligned(1)
        u=seq[0].copy()
        u[500:]=0.
        np.testing.assert_array_equal(targets(u)[:400],targets(seq[0])[:400])
        Y=[targets(v) for v in seq]
        X=[v[100:,None] for v in seq]
        a=predict(X,Y)[0]
        Y[-1][:]=0
        np.testing.assert_array_equal(a,predict(X,Y)[0])
    def test_reference(self):
        rows=read('slip')
        self.assertEqual(len(rows),188)
        for r in rows:
            self.assertGreater(float(r['projection'])*(-1)**int(r['extra']),.8)
        self.assertEqual(len(read('regimes')),2001)
        self.assertEqual(len(read('transfer')),400)
        self.assertEqual(len(read('big')),15)
    def test_fem_validation(self):
        conv=read('fem_convergence')
        vs=read('fem_vs_bem')
        harm=read('fem_harmonics')
        dyn={r['metric']:r for r in read('fem_dynamics')}
        self.assertEqual(len(conv),48)
        self.assertEqual(len(harm),12)
        for r in vs:
            if r['kind']=='interior100_mean' and r['bem_case']=='bem_fine':
                self.assertLess(float(r['rel_diff_pct']),1.0)
        self.assertLess(float(dyn['equilibrium_z0']['rel_diff_pct']),0.2)
        self.assertLess(float(dyn['2T_proj_slip']['fem']),-0.95)
        self.assertGreater(float(dyn['rc_MC10']['fem']),5.0)
    def test_extensions_fem_pnn_snn(self):
        er=read('fem_edge_refined')
        self.assertGreaterEqual(len(er),30)
        for r in er:
            if r['case']=='edge_p3_25um_inner030' and r['metric'].startswith('int100_'):
                self.assertLess(float(r['edge_val_or_mean_pct']),0.75)
                self.assertLess(float(r['prev_p4_or_max_pct']),0.90)
        j9=read('pnn_jacobian_9ch')
        ranks={(int(r['N']),r['channels']):int(r['rank']) for r in j9}
        self.assertEqual(ranks[(4,'5ch')],5)
        self.assertEqual(ranks[(4,'9ch')],9)
        self.assertEqual(ranks[(8,'9ch')],9)
        pext=read('pnn_extended')
        self.assertGreater(len(pext),400)
        snn_th=read('snn_threshold')
        self.assertTrue(any(int(r['n_flips'])==0 for r in snn_th))
        self.assertTrue(any(int(r['n_flips'])==1 and abs(float(r['dtheta_deg']))>170 for r in snn_th))
        snn_ref=read('snn_refractory')
        by_gap={int(r['gap_cycles']):int(r['n_flips']) for r in snn_ref}
        self.assertEqual(by_gap[8],0)
        self.assertEqual(by_gap[12],1)
        self.assertEqual(by_gap[16],2)
        snn_rob=read('snn_robust')
        dop=next(r for r in snn_rob if r['condition']=='dop853_vs_verlet')
        self.assertEqual(int(dop['supra_fire_ok']),1)

