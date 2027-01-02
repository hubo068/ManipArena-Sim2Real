"""Negative controls and synthetic publication checks, no updates."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import flow
from scope26 import TAGS, ids, VERSIONS, PLAN, ROOT
import report26
from cal26 import evaluate
from stats26 import compare, verify_pairs, paired, check, ARMS, VIEWS
from path26 import DONOR


class Contract(unittest.TestCase):
    def test_population(self):
        expected = [v for k in TAGS for v in ids(k)]
        self.assertEqual(len(set(expected)),37632)
        self.assertEqual({int(s.split("_")[-2]) for s in expected},set(range(8,24)))
        pipeline = flow.stages(ROOT/"preview")
        self.assertEqual(sum(q["cost"] for q in pipeline),16800)
        self.assertEqual(len(pipeline[-3]["outputs"]),59)
        self.assertEqual({q.name for q in pipeline[-1]["outputs"]},
                         {"V26.md","V26_tables.md","V26.html","checks.json"})

    def test_corrupt_pair(self):
        u = np.ones((2,16,16))
        q = paired(u)
        self.assertEqual(q["ci"],[1.,1.])
        check(u,q)
        q["ci"][1] += .001
        with self.assertRaises(AssertionError):
            check(u,q)
        for x in (np.zeros((2,24,16)),np.full_like(u,np.nan),u[:1]):
            self.assertRaises(ValueError,paired,x)

    def test_render(self):
        doc = dict(tasks={},decisions=dict.fromkeys(PLAN["hypotheses"],False),score_sha256="0"*64)
        sem = dict(real_check_y=np.zeros((384,3,6)),real_check_mask=np.zeros((384,3,6),bool))
        series = [dict(E_prob=np.zeros((384,3,3)),E_delta=np.zeros((384,3,6)))]
        cal = evaluate(sem,series,"E")
        for t,seeds in VERSIONS.items():
            x = np.broadcast_to(np.arange(7.)[None,:,None,None,None],(len(seeds),7,3,16,16))
            scores = dict(goal=x,packet=x)
            diffs = compare(scores)
            verify_pairs(scores,diffs)
            self.assertEqual(diffs["goal_motion-cls_E"]["ci"],[-1.,-1.])
            p = {k+"_"+u:diffs["goal_motion-cls_E"] for k in
                 ("zero100","zero500","zero1000","swap100","swap1000")
                 for u in ("change","move","goal_change","goal_move")}
            doc["tasks"][t] = dict(paired=diffs,scores={k:dict.fromkeys(VIEWS,[0]*3) for k in scores},
                  paths={v:dict.fromkeys(ARMS,p) for v in DONOR},
                  relation={v:dict.fromkeys(ARMS,cal) for v in ("motion","actor")})
        main,extra = report26.build(doc,dict(history=dict(issued_demo=0),frames=528),
                                    dict(direct90_max=0.,by_horizon=[0]*3,parameters=1))
        page = report26.render(main,extra,doc)
        self.assertGreater(report26.verify_page(page,main,extra,doc),4000)
        with self.assertRaises(Exception):
            report26.verify_page(page.replace("<td>积木","<td>水果",1),main,extra,doc)
