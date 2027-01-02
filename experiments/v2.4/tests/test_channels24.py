"""Negative controls for endpoint alignment, consensus and missing feedback."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from feedback24 import packet
from semantic24 import pair,summarize


class SemanticHistory(unittest.TestCase):
    def test_missing_is_not_state(self):
        x = np.ones((5,14))
        z = packet(np.arange(5),x,4)
        self.assertFalse(z["issued_valid"].any())
        self.assertFalse(z["issued"].any())
        self.assertFalse(z["difference"].any())
        np.testing.assert_array_equal(z["measured"],x)

    def test_late_and_missing(self):
        x = np.ones((5,14))
        y = x*3
        y[2] = np.nan
        z = packet(np.arange(5),x,4,command=y,valid=np.array([1,1,0,1,1],bool),
                   received=np.array([0,1,2,3,5]))
        self.assertEqual(z["issued_valid"].tolist(),[True,True,False,True,False])
        self.assertEqual(z["difference"][:,0].tolist(),[-2,-2,0,-2,0])
        with self.assertRaises(ValueError):
            packet(np.arange(5),x,3)

    def test_disagreement(self):
        a = ["apple",[0,10,32,19],[10,20,10,20],[40,35,40,35],None]
        b = [*a[:3],[40,35,57,35],None]
        y,m,k = pair("fruit",a,b)
        np.testing.assert_allclose(y,[.1,.05,0,0,0,0])
        self.assertEqual(m.tolist(),[True,True,False,False,False,False])
        self.assertFalse(pair("fruit",a,["pear",*b[1:]])[1].any())
        with self.assertRaises(ValueError):
            pair("fruit",a,["apple",[-1,2,3,4],*a[2:]])

    def test_no_button_shortcut(self):
        p = [130,45,130,45]
        a = ["button",p,p,[130,40,138,40],None]
        y,m,_ = pair("buttons",a,a)
        self.assertEqual(m.tolist(),[False,False,True,True,False,False])
        scores = summarize(y[None],m[None],dict(A=y[None,None]))
        self.assertEqual(scores["moving"]["n"],1)
        self.assertEqual(scores["moving"]["A"],0)
        self.assertEqual(scores["moving"]["zero"],8)
        self.assertIsNone(scores["still"]["zero"])
