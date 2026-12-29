import csv,sys,unittest
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'experiments/v03'))
from pnn03_core import banks,command,stream,features,fit,dataset,OUT
from check03 import checks
from stats_pnn import read,holm

class PNN03(unittest.TestCase):
    def test_physics(self):
        checks()

    def test_stream_causality(self):
        u,_=dataset('wave',7,0,6)
        for par in banks()['joint']:
            a,d=command(u,par)
            self.assertTrue(500<=a.min()<=a.max()<=4000)
            self.assertTrue(100<=d.min()<=d.max()<=300)
            v=u.copy()
            v[:,6:]*=-1
            for x,y in zip(command(v,par),(a,d)):
                np.testing.assert_equal(x[:,:6],y[:,:6])
            v=u.copy()
            v[3:]*=-1
            x,s=stream(2,u,par,7,0)
            y,t=stream(2,v,par,7,0)
            self.assertEqual(s[0]+t[0],0)
            np.testing.assert_equal(x[:3],y[:3])
            np.testing.assert_allclose(features(x),features(x[:,::-1]))

    def test_test_set_is_unused(self):
        data=[dataset('xor',13,j) for j in range(3)]
        X,Y=map(list,zip(*data))
        a=fit('xor',X,Y)
        X[2][:]=0
        Y[2][:]=1-Y[2]
        b=fit('xor',X,Y)
        for x,y in zip(a[1],b[1]):
            np.testing.assert_equal(x,y)

    def test_design(self):
        self.assertTrue(all(x['test']=='-1.0' for x in read('screen')))
        self.assertEqual(len(read('confirm')),6510)
        self.assertEqual(len(read('paired')),28)
        self.assertEqual(len(read('ablate')),360)
        self.assertEqual(len(read('opt_test')),360)
        self.assertTrue(all(float(x['test'])>=0 for x in read('tests')+read('opt_test')))
        for x in read('dop'):
            if int(x['h'])==192:
                self.assertLess(float(x['worst_um']),.03)
        a=holm([dict(p=.01),dict(p=.02),dict(p=.05)])
        np.testing.assert_allclose([r['holm'] for r in a],[.03,.04,.05])
