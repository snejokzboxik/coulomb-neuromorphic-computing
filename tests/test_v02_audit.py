"""Causality, sampling and dimensional checks independent of archived scores."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src/v02'), str(ROOT/'experiments/v02')]
from responses import load, particles, initial, center, response, rngseq
from pnn_extended import camera_features, shape_features, evolve9
from snn_excitable import evolve_snn


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load()
        cls.p = particles(8)
        cls.x = initial(8, center(cls.g, cls.p, 260))

    def test_prefix(self):
        u = rngseq(1, 110)
        for mode in ('both','phase','fm','quad','dip','cap','hom','mix','second'):
            with self.subTest(mode=mode):
                def run(seq):
                    y,s = response(self.g,self.p,seq,mode=mode,start=self.x,samples=2)
                    self.assertEqual(s[0],0)
                    return y[:200]
                np.testing.assert_array_equal(run(u),run(u[:100]))
                np.testing.assert_array_equal(run(u),run(np.r_[u[:100],-u[100:]]))

    def test_invalid_stride(self):
        for samples in (0,5,49):
            with self.assertRaises(ValueError):
                response(self.g,self.p,np.zeros(2),samples=samples,steps=48)

    def test_noise_stream(self):
        def run(seed):
            return response(self.g,self.p,np.zeros(5),noise=296,thermal_seed=seed)[0]
        np.testing.assert_array_equal(run(1),run(1))
        self.assertFalse(np.array_equal(run(1),run(2)))

    def test_camera(self):
        x = np.zeros((700,12))
        measured = camera_features(x,4,'coords',.5,71)
        shape = camera_features(x,4,'shape9',.5,71)
        np.testing.assert_array_equal(shape,shape_features(measured,4))
        np.testing.assert_array_equal(shape[:400],camera_features(x[:400],4,'shape9',.5,71))

    def test_exact_endpoint(self):
        # Gravity only, no drag. Closed form after a 10 ms interval.
        g = (np.zeros((9,9,9,9)),-2.,.5)
        p = particles(1)
        p[0,3] = 0.
        x = np.zeros((1,6))
        x[0,2] = 2.
        trace,z,status = evolve_snn(g,p,x,0.,100.,0.,0.,0.,np.zeros(1),32)
        self.assertEqual(status,0)
        np.testing.assert_array_equal(trace[-1],z[:,:3])
        y,status = evolve9(g,p,x,0.,100.,0.,0.,0.,0.,np.zeros(4),1,32)
        self.assertEqual(status,0)
        for state in (y,z):
            self.assertAlmostEqual(state[0,2],2.-9810.*.01**2/2)
            self.assertAlmostEqual(state[0,5],-98.1)

