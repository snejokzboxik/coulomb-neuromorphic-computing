import csv
import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments/v04'))
import prc04_core as core


class IndependentAudit(unittest.TestCase):
    def test_forecast_prefix(self):
        for generator in (core.ar2_stream, core.mackey_glass_stream):
            for seed in (3, 14, 93):
                short, long = (generator(length, seed) for length in (230, 901))
                for a, b in zip(short, long):
                    np.testing.assert_array_equal(a, b[:len(a)])
                np.testing.assert_array_equal(short[0][1:], short[1][:-1])
                if len(short) == 3:
                    np.testing.assert_array_equal(short[0][5:], short[2][:-5])

    def test_null_rebuild(self):
        rng = np.random.default_rng(5)
        U = rng.uniform(-1, 1, (9, 80))
        for m in (10, 12):
            targets = np.stack([core._legendre_basis(u, 20, m)[0] for u in U])
            pred = targets[0]*.5
            naive = 1 - ((targets-pred)**2).mean(axis=1)/targets.var(axis=1)
            np.testing.assert_allclose(core._max_null(U,20,m,pred.T.copy()),
                                       np.maximum(0,naive.max(axis=1)), atol=1e-12)
        with self.assertRaises(ValueError):
            core.compute_ipc([pred]*3,[U[0]]*3,wash=20,n_surr=20,q=.999)

    def test_causal_limits(self):
        x = np.zeros(20)
        for mask in (np.ones(5), np.ones(3)):
            with self.assertRaises(ValueError):
                core.build_drive(x,encoding='time_code',mask=mask)
        with self.assertRaises(ValueError):
            core.digital_control_features([x]*3,'delay_line',10,2,0)
        with self.assertRaises(ValueError):
            core.make_iid_targets(x,9)
        # A future large step must not alter filtering of earlier tiny steps.
        x[3] = 1.e-6
        a = core.build_drive(x,prep=0,tau_ms=2)[0]
        x[-1] = 1.
        b = core.build_drive(x,prep=0,tau_ms=2)[0]
        np.testing.assert_array_equal(a[:-64],b[:-64])

    def test_phase_and_dipole(self):
        x = np.array([1.,-1.,.5])
        s,f,h = core.build_drive(x,encoding='fm',prep=0)
        p = core.make_particles(1)
        z = core.initial(1,core.center(core.G_NOM,p,260.),13)
        _,st = core.evolve(core.G_NOM,p,z,s,f,h)
        self.assertAlmostEqual(st[-1], 2*np.pi*(80+2*x).sum()/80)
        s,_,_ = core.build_drive(x,encoding='dip_cap',prep=0)
        np.testing.assert_array_equal(2*s[:,3],10*x)
        np.testing.assert_array_equal(s[:,2],260+8*x)

    def test_capacity_positive_control(self):
        u=core.make_uniform_splits(14,sizes=(500,300,400))
        z=core.digital_control_features(u,'delay_line',6,120,0)
        result=core.compute_ipc(z,u)
        self.assertAlmostEqual(result['MC_lin_corr'],5.,places=5)
        self.assertLess(result['IPC_nl_corr'],.05)

    def test_preparation_and_finite_difference(self):
        d=ROOT/'data/review'
        with (d/'derivative.csv').open() as f:
            r=list(csv.DictReader(f))
        self.assertEqual(len(r),24)
        self.assertTrue(all(float(x['delta_um'])<1.e-5 for x in r if float(x['epsilon'])==1.e-4))
        with (d/'fading.csv').open() as f:
            for row in csv.DictReader(f):
                self.assertLessEqual(float(row['assignment_um']),float(row['labels_um'])+1.e-9)

    def test_plate_sources(self):
        folder=ROOT/'figures/review'
        with (folder/'manifest.csv').open(encoding='utf8') as f:
            plates=list(csv.DictReader(f))
        self.assertEqual(len({r['stem'] for r in plates}),31)
        for r in plates:
            for ext in ('pdf','svg','png'):
                p=folder/(r['stem']+'.'+ext)
                self.assertGreater(p.stat().st_size,1000)
        with np.load(ROOT/'data/review/timing.npz') as data:
            np.testing.assert_array_equal(data['target'][1:],data['u'][:-1])
            np.testing.assert_array_equal(data['mask'],core.default_mask(4))
            self.assertEqual(data['y'].shape,(500,4,8,3))

