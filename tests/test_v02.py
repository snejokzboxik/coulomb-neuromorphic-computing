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
    def test_massive_sweeps_onn_snn_pnn(self):
        atlas=read('onn_2t_atlas')
        self.assertGreaterEqual(len(atlas),700)
        self.assertTrue(any(r['regime']=='2T' for r in atlas))
        self.assertTrue(any(r['regime']=='4T' for r in atlas))
        self.assertGreaterEqual(sum(1 for r in atlas if r['rms_T_mm']!='nan' and float(r['rms_T_mm'])>0.005),10)
        ret=read('onn_2t_retune_disorder')
        q1=[r for r in ret if r['variable']=='q' and float(r['sigma'])==0.01]
        self.assertEqual(len(q1),24)
        self.assertGreaterEqual(sum(int(r['retuned_pass']) for r in q1),15)
        coupled=read('onn_coupled_ising')
        locks=[r for r in coupled if r['mode']=='M2_electrical_lock' and float(r['J_or_param'])!=0.0]
        self.assertGreaterEqual(len(locks),6)
        for r in locks:
            self.assertGreaterEqual(int(r['valid_n']),10)
            self.assertEqual(int(float(r['val2'])),int(r['valid_n']))
            self.assertAlmostEqual(float(r['success_frac']),1.0)
        bm={r['task']:r for r in read('onn_benchmarks')}
        self.assertAlmostEqual(float(bm['M4_maxcut_ring4']['success_frac']),1.0)
        self.assertGreaterEqual(float(bm['M4_maxcut_weighted4']['success_frac']),0.9)
        self.assertGreater(float(bm['M4_hopfield_recall']['success_frac']),0.5)
        sa=read('snn_param_atlas')
        self.assertGreaterEqual(len(sa),300)
        self.assertGreaterEqual(sum(1 for r in sa if float(r['d_um'])==40.0 and r['I_th_V']!='nan'),50)
        p6=sum(1 for r in sa if r['one_sub_quiet']=='1' and r['int_short_fires']=='1' and r['int_long_quiet']=='1' and r['ref_2flips_ok']=='1')
        self.assertGreaterEqual(p6,80)
        sv2=read('snn_v2_criteria')
        integ={int(r['param']):r for r in sv2 if r['test']=='integration'}
        self.assertEqual(int(integ[0]['n_flips']),1)
        self.assertEqual(int(integ[1]['n_flips']),0)
        by_test={r['test']:r for r in sv2 if r['test']!='integration'}
        self.assertEqual(int(by_test['dop_local_sub']['n_flips']),0)
        self.assertEqual(int(by_test['dop_oseen_sub']['n_flips']),0)
        self.assertEqual(int(by_test['dop_local_sup']['n_flips']),1)
        self.assertGreater(abs(float(by_test['dop_local_sup']['dtheta_deg'])),170.0)
        self.assertEqual(int(by_test['dop_oseen_sup']['n_flips']),1)
        self.assertGreater(abs(float(by_test['dop_oseen_sup']['dtheta_deg'])),170.0)
        casc=read('snn_cascade')
        self.assertGreaterEqual(len(casc),20)
        for r in casc:
            self.assertLess(abs(float(r['N2_coulomb_kick_deg'])),1.0)
        po=read('pnn_deep_opt')
        self.assertGreaterEqual(len(po),200)
        pp=read('pnn_deep_paired')
        for t in ('moons','spirals','sectors','regression'):
            row=next(r for r in pp if r['task']==t and float(r['noise_um'])==0.5 and r['model']=='tuned')
            self.assertLess(float(row['ci_high']),0.0)
        tr1={r['model']:float(r['model_mean']) for r in pp if r['task']=='transfer_reg_d1pct'}
        self.assertLess(tr1['tuned'],tr1['gain_only'])
        self.assertLess(tr1['tuned'],tr1['fixed'])

