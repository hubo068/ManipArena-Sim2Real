"""Aggregate-only regression tests, no experimental records."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import report13 as r


class TestReport13(unittest.TestCase):
    def setUp(self):
        self.doc = dict(tasks={}, decisions=dict.fromkeys(r.PRIMARY,False),
                        score_sha256="a"*64,seeds=list(range(261270,261277)))
        self.fit = dict(tasks={}, heads=63, steps=100800)
        self.models = {}
        for t,(n,m,l) in r.COUNTS.items():
            paired = {}
            for k in r.PAIRS:
                paired[k] = dict(diff=0.,seeds=[0.]*7,ci=[-.2,.2],seed_win=0,
                                 better=0,worse=0,equal=m if k.startswith("sim_") else n if
                                 k in (*r.GOAL,"reliability") else l,best=0.,worst=0.)
            goals = {d:dict.fromkeys(r.SOURCE,1.) for d in ("real","sim")}
            sets = {s:{} for s in r.SOURCE}
            ex = {s:{} for s in r.SOURCE}
            for s,c in r.branches():
                sets[s][c] = {k:dict(mean=1.,end=1.,follow=.5,arrival=.5,p95=1.,residual=.8,
                                     count=7*l,ik=1,caps=0,p95_ms=1.) for k in r.CASE}
                ex[s][c] = dict(clean=1.,pulse=1.,residual=.8)
            cal = {d:dict(mean_p=.5, rate=.5, prior=.5, ece=0., brier=.25, prior_brier=.25,
                   bins=[dict(n=7*size if j==2 else 0, mean_p=.5 if j==2 else None,
                              rate=.5 if j==2 else None) for j in range(5)])
                   for d,size in (("sim",m), ("real",n))}
            self.doc["tasks"][t] = dict(real_n=n,sim_n=m,loop_n=l,sets=sets,goals=goals,
                                        example=dict(goals=goals["real"],sets=ex),paired=paired,calibration=cal)
            for i in self.doc["seeds"]:
                self.models[t,i] = dict(models={k:dict(parameters=13 if k=="confidence" else 8966,
                    steps=800 if k=="confidence" else 2000,loss=[.1]*(2 if k=="confidence" else 5))
                    for k in ("confidence","blind","adaptive")})

    def test_bad_calibration(self):
        self.doc["tasks"]["blocks"]["calibration"]["real"]["ece"] = .01
        with self.assertRaisesRegex(ValueError,"calibration"):
            r.study(self.doc,self.fit)

    def test_verdict(self):
        self.assertIn("未获支持",r.study(self.doc,self.fit))
        self.assertIn("261276",r.appendix(self.doc,self.fit,self.models))
        self.doc["decisions"]["tracking"]=True
        with self.assertRaisesRegex(ValueError,"verdict"):
            r.study(self.doc,self.fit)

    def test_wrong_count(self):
        self.doc["tasks"]["blocks"]["sets"]["visual"]["adaptive"]["pulse"]["count"] -= 1
        with self.assertRaisesRegex(ValueError,"branch"):
            r.study(self.doc,self.fit)

    def test_wrong_sign(self):
        self.doc["tasks"]["fruit"]["goals"]["real"]["fused"] = 1.5
        with self.assertRaisesRegex(ValueError,"paired"):
            r.study(self.doc,self.fit)

    def test_plots(self):
        tasks = self.doc["tasks"]
        page = "".join(r.figure(tasks,k) for k in r.PRIMARY)
        r.audit_figures(page,tasks)
        for wrong in (page.replace('x1="','x1="1',1),page.replace("+0.200","+0.300",1)):
            with self.assertRaisesRegex(ValueError,"plot"):
                r.audit_figures(wrong,tasks)

    @unittest.skipUnless(find_spec("markdown_it"),"A10 renderer required")
    def test_page(self):
        md = r.study(self.doc,self.fit)
        extra = r.appendix(self.doc,self.fit,self.models)
        page = r.render(md,extra,self.doc["tasks"])
        r.audit_figures(page,self.doc["tasks"])
        self.assertGreater(r.audit_tables(page,[md,extra]),1000)
        with self.assertRaisesRegex(ValueError,"cell"):
            r.audit_tables(page.replace("<td>","<td>x",1),[md,extra])
