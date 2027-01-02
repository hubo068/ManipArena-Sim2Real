"""Synthetic empty, occlusion, threshold and publication failures."""
import unittest
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import flow
from dense25 import consent, dense
from score25 import evaluate
from scope25 import PLAN


def track():
    return ["apple",[160,60,32,18],[[100+5*i,60,45,88,111+5*i,67,2,1] for i in range(11)]]


class Audit(unittest.TestCase):
    def test_nulls_and_agreement(self):
        a,b = track(),track()
        b[2][4][:2] = None,None
        b[2][4][6] = 0
        b[2][5][3] += 17
        ok,x,state,box = consent(a,b)
        self.assertTrue(ok)
        self.assertTrue(np.isnan(x[4,0]).all() and np.isnan(x[5,2]).all())
        self.assertEqual(state[4].tolist(),[-1,-1,-1])
        self.assertEqual(state[10].tolist(),[2,1,1])
        b[0] = "banana"
        self.assertFalse(consent(a,b)[0])
        b[2][3][1] = None
        self.assertRaises(ValueError,consent,a,b)

    def test_intervening_dropout(self):
        a,b = track(),track()
        docs = [{"real_fit_0":[q]} for q in (a,b)]
        y,m,aux,_ = dense("real_fit",1,docs)
        self.assertEqual(m.sum(),18)
        self.assertAlmostEqual(y[7,2,0]*320,50)
        self.assertEqual(y[7,2,4],0)
        for j in range(2,9):
            b[2][j][2:4] = None,None
        y,m,aux,_ = dense("real_fit",1,docs)
        self.assertEqual(m[7,2].tolist(),[True,True,False,False,True,True])

    def test_probability_and_conditional(self):
        target = np.zeros((384,3,6),np.float32)
        mask = np.zeros_like(target,bool)
        target[7,2,0] = 8/320
        mask[7,2,:4] = True
        z = dict(real_check_y=target,real_check_mask=mask)
        q = dict(E_prob=np.full((384,3,3),.5),E_delta=target)
        data = evaluate(z,[q,q],"E")
        self.assertEqual(data["moving"]["n"],1)
        self.assertAlmostEqual(data["1000"]["soft"],2,places=5)
        self.assertAlmostEqual(data["1000"]["hard"],0,places=5)
        self.assertEqual(data["1000"]["brier"],.25)
        self.assertIsNone(data["100"]["accuracy"])
        q["E_prob"][7,2,0] = 2.
        with self.assertRaises(Exception):
            evaluate(z,[q],"E")

    def test_contract(self):
        work = flow.ROOT/".sim-work/runs"/PLAN["run_id"]
        steps = flow.stages(work)
        self.assertEqual(sum(s["cost"] for s in steps),16800)
        self.assertEqual(len(steps),27)
        self.assertEqual({p.name for p in steps[-1]["outputs"]},
                         {"V25.md","V25_tables.md","checks.json","V25.html"})
        self.assertEqual(len(steps[-3]["outputs"]),45)
        self.assertEqual(sum(x["name"].startswith("train_") for x in steps),21)
