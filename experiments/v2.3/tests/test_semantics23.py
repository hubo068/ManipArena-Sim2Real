"""Cross-checks for paid-stage boundaries, proxy offset and dual-arm metrics."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import diagnostics23
import score23
import scope23


class Semantics(unittest.TestCase):
    def test_shifted_state_only(self):
        x = np.arange(24*28).reshape(24,28)
        c = dict(x=x, action=np.roll(x[:,:14],-1,axis=0), t=np.array([6,7]))
        self.assertEqual(diagnostics23.align(c),23)
        c["action"][12,1] += 1
        with self.assertRaises(Exception):
            diagnostics23.align(c)

    def test_metric(self):
        y = {k:np.zeros((384,n,2,7)) for k,n in (("sg",3),("packet",5))}
        p = {a+"_full_"+k:y[k].copy() for k in y for a in "RAE"}
        p["E_full_sg"][:,2,1,:2] = [.003,.004]
        p["R_full_packet"][:,0,0,2] = .010
        for alt in (True,False):
            q = score23.metrics(y,p,alt)
            np.testing.assert_allclose(q["goal"][:,0],[0,0,5])
            np.testing.assert_allclose(q["packet"][:,0],[2,0,0])
        p["A_full_packet"][0,1,1,0] = np.nan
        with self.assertRaises(Exception):
            score23.metrics(y,p,False)

    def test_unique(self):
        ids = [key for t in scope23.TAGS for key in scope23.ids(t)]
        self.assertEqual((len(ids),len(set(ids))),(32256,32256))
        self.assertEqual(len(set(scope23.UNITS)),21)
