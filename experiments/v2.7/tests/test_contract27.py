"""Population, geometry, time, statistics and final report failure cases."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import flow
from scope27 import TAGS, ids, VERSIONS, PLAN, ROOT, NEW, ARMS
import report27
import pack27
from score27 import checked, quarter
from stats27 import check, paired


class Contract(unittest.TestCase):
    def test_budget(self):
        expected = [v for k in TAGS for v in ids(k)]
        self.assertEqual(len(set(expected)),43008)
        self.assertEqual({int(s.split("_")[-2]) for s in expected},set(range(8,24)))
        pipeline = flow.stages(ROOT/"preview")
        self.assertEqual(sum(q["cost"] for q in pipeline if q["kind"]=="train"),16800)
        self.assertEqual(sum(q["cost"] for q in pipeline if q["kind"]=="rollout"),64)
        self.assertEqual(len(pipeline[-3]["outputs"]),75)
        self.assertEqual({q.name for q in pipeline[-1]["outputs"]},
                         {"V27.md","V27_tables.md","V27.html","checks.json"})

    def test_ci(self):
        for n in (1,2,3):
            d = np.ones((n,16,16))
            r = checked(d)
            self.assertEqual(r["ci"],[1.,1.])
            r["ci"][1] += .01
            with self.assertRaises(AssertionError):
                check(d,r)
        self.assertRaises(ValueError,paired,np.ones((2,24,16)))

    def test_rebase(self):
        a = np.zeros((2,344),dtype="f")
        a[:,14:26] = 2.
        p = np.zeros((2,5,2,7))
        p[...,0] = np.arange(1,6)[:,None]*.01
        p[...,5] = np.arange(1,6)[:,None]*.1
        p[...,6] = .2
        b = pack27.advance(a,p)
        h = b[:,26:96].reshape(2,5,2,7)
        np.testing.assert_allclose(h[0,:,0,0],[-.4,-.3,-.2,-.1,0.],atol=1.e-6)
        np.testing.assert_allclose(h[1,:,1,5],[-.8,-.6,-.4,-.2,0.],atol=1.e-6)
        np.testing.assert_allclose(b[0,:7],[.2,0,0,0,0,.5,.2])
        np.testing.assert_array_equal(b[:,14:26],a[:,14:26])

    def test_interpolate(self):
        y = dict(packet=np.zeros((384,5,2,7)))
        y["packet"][:,4,:,0] = .025
        g = np.zeros((384,3,2,7))
        g[...,0] = np.array([.01,.05,.10])[:,None]
        p = {a+"_full_sg":g for a in ARMS}
        np.testing.assert_allclose(quarter(y,p,"actor",False),0,atol=1.e-8)
        np.testing.assert_allclose(quarter(y,p,"aligned",True),25,atol=1.e-8)

    def test_export(self):
        from collections import defaultdict
        from report27 import N, PHY
        d = checked(np.zeros((1,16,16)))
        tasks = {}
        for t in VERSIONS:
            row = defaultdict(float)
            tasks[t] = dict(scores=defaultdict(lambda:dict.fromkeys(N,[1.,2.,3.])),
                            paired=defaultdict(lambda:d),
                            relation=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:row))),
                            sensitivity={"packet":dict.fromkeys(ARMS,d)})
        z = dict.fromkeys(PHY,1.)
        doc = dict(tasks=tasks,decisions=dict.fromkeys(PLAN["hypotheses"],False),
                   physical=dict(actor=z,aligned=z,paired=dict.fromkeys(PHY,d)),score_sha256="0"*64)
        probe = dict(direct90_max=0.,branches=dict.fromkeys(NEW,dict(parameters=1,trainable=1,
                    actor=1,actor_mean=1,shifts=[0.]*5,by_horizon=[0.]*3)))
        main,extra = report27.build(doc,dict(history=dict(issued_demo=0)),probe)
        page = report27.render(main,extra,doc)
        self.assertGreater(report27.verify_page(page,main,extra,doc),1000)
        with self.assertRaises(Exception):
            report27.verify_page(page.replace("<td>积木","<td>水果",1),main,extra,doc)
