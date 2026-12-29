import csv
import unittest
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parents[1]/'data/three'


def read(name):
    with (D/(name+'.csv')).open() as fp:
        return list(csv.DictReader(fp))


class ThreeMethods(unittest.TestCase):
    def test_bounds_and_splits(self):
        rows=read('pnn')
        self.assertEqual(len(rows),190)
        for row in rows:
            self.assertEqual(row['failed'],'0')
            if row['index']=='-1':
                continue
            for col,delta,low,high in [('RF_V','delta_RF',500,4000),('DC_V','delta_DC',100,300)]:
                v,d=float(row[col]),float(row[delta])
                self.assertGreaterEqual(v-d,low)
                self.assertLessEqual(v+d,high)
        rc=read('rc')
        self.assertEqual(len(rc),450)
        for x in rc:
            self.assertEqual(x['status'],'0')
            if int(x['N'])>1:
                self.assertGreater(float(x['min_mm']),.04)
                self.assertLessEqual(float(x['radius_mm']),2.5)
                self.assertGreaterEqual(float(x['zmin_mm']),.4)

    def test_angle_and_clearance(self):
        for gap in (-1,1,12):
            with np.load(D/f'dop_2750_1_{gap}.npz',allow_pickle=False) as f:
                r=f['r']
                angle=np.unwrap(np.arctan2(r[:,1],r[:,0]))
                self.assertAlmostEqual(abs(angle[-1]-angle[0]),np.pi if gap==1 else 0.,delta=.01)
                self.assertGreater(np.linalg.norm(r,axis=1).min(),.04)
                self.assertEqual(np.sum(f['seq']==2750),1 if gap<0 else 2)

    def test_complete_confirmation(self):
        rows=read('retune')
        self.assertEqual(len(rows),240)
        self.assertEqual(len({(x['steps'],x['level'],x['seed'],x['gap']) for x in rows}),240)
        self.assertEqual(len(read('nonideal')),900)
        self.assertEqual(len(read('confirm')),1080)
