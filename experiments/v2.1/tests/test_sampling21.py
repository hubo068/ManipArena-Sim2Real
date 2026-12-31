"""Counterexamples for invalid comparisons, partial coverage and local-clock drift."""
import unittest
import numpy as np

from base21 import SCALES
from train21 import paired, schedule, matrix
from shots21 import select
from shots20 import select as original


class Sampling(unittest.TestCase):
    def test_nested(self):
        n = 289
        sizes = 150+(np.arange(n)*7)%304
        ids = list(range(n))[::-1]
        z = select(ids,sizes)
        for k,v in original(ids,sizes).items():
            np.testing.assert_array_equal(v,z[k][:768])
        for m in SCALES:
            self.assertEqual(len(set(z["episode"][:m*64])),m)
        k = n-1-z["episode"]
        np.testing.assert_array_equal(z["frame"],z["rows"]-(sizes.cumsum()-sizes)[k]+2)
        self.assertTrue((z["frame"]+20<z["lengths"]).all())

    def test_equal_real_exposure(self):
        for m in SCALES:
            s = schedule(261270,m)
            paired(s)
            for key in "RACE":
                rows = s[key]
                self.assertEqual(rows.shape,(51200 if key=="R" else 102400,3))
                self.assertEqual(len(set(rows[rows[:,0]==0,1])),m*64)
                self.assertEqual(len(set(rows[rows[:,0]==1,1])),768 if key in "CE" else 0)
            s["E"][-1,2] = (s["E"][-1,2]+1)%3
            with self.assertRaises(ValueError):
                paired(s)

    def test_no_sim_input_and_no_labels_as_features(self):
        data = (np.zeros((3,384,247),"f"),np.zeros((384,6),"f"),np.arange(384))
        s = schedule(261270,6)
        x,y,first = matrix(s["R"],6,data)
        data[1][:] = 1
        a,b,second = matrix(s["R"],6,data)
        self.assertTrue((x==a).all() and (y!=b).all())
        self.assertEqual(first["features"],second["features"])
        self.assertEqual(first["episodes"]["sim"],0)
        self.assertNotEqual(first["labels"],second["labels"])
        with self.assertRaises(ValueError):
            matrix(s["C"],6,data)

    def test_missing_window_rejected(self):
        s = schedule(261270,6)["R"].copy()
        s[s[:,1]==383,1] = 0
        with self.assertRaises(ValueError):
            matrix(s,6,None)
