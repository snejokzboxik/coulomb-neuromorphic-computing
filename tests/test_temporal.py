import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reservoir import targets, trajectory, readout

class TemporalChecks(unittest.TestCase):
    def test_prefix(self):
        x=np.random.default_rng(1).uniform(-1,1,80)
        y=x.copy()
        y[50:]*=-1
        np.testing.assert_array_equal(targets(x,10)[:50],targets(y,10)[:50])
        a,lo,hi=trajectory(x,1.,.1,.45,3,64)
        b,_,_=trajectory(y,1.,.1,.45,3,64)
        np.testing.assert_array_equal(a[:50],b[:50])
        self.assertGreater(lo,.1)
        self.assertLess(hi,2.)
        np.testing.assert_array_equal(targets(x,10)[10:,0],x[9:-1])

    def test_label_isolation(self):
        r=np.random.default_rng(2)
        x=[r.normal(size=(40,2)) for _ in range(3)]
        y=[r.normal(size=(40,3)) for _ in range(3)]
        p,_=readout(*x,y,[.01,1.])
        y[-1][:]=999
        q,_=readout(*x,y,[.01,1.])
        np.testing.assert_array_equal(p,q)

