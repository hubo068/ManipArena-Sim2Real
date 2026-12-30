"""Aggregate-only regression tests, no experimental records."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import report14 as r


class TestReport14(unittest.TestCase):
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
                                 k in r.GOAL else l,best=0.,worst=0.)
            goals = {d:dict.fromkeys(r.SOURCE,1.) for d in ("real","sim")}
            sets = {c:{k:dict(mean=1.,end=1.,follow=.5,arrival=.5,residual=.8,
                              count=7*l,ik=1,caps=0,p95_ms=1.) for k in r.CASE} for c in r.CTRL}
            gain = {d:dict(mean_pred=.25,mean_true=0.,mae=.25,hist=[0,7*size,0,0,0],
                           chosen=7*size,wins=0) for d,size in (("sim",m),("real",n))}
            self.doc["tasks"][t] = dict(real_n=n,sim_n=m,loop_n=l,sets=sets,goals=goals,
                                        paired=paired,gain=gain)
            for i in self.doc["seeds"]:
                self.models[t,i] = dict(models={k:dict(parameters=52 if k=="gain" else 8966,
                    steps=800 if k=="gain" else 2000,loss=[.1]*(2 if k=="gain" else 5))
                    for k in ("gain","track","recover")})

    def test_histogram(self):
        self.doc["tasks"]["blocks"]["gain"]["real"]["hist"][0] = 1
        with self.assertRaisesRegex(ValueError,"histogram"):
            r.study(self.doc,self.fit)

    def test_gain_direction(self):
        a = self.doc["tasks"]["fruit"]
        a["goals"]["real"]["gain"] = .5
        a["gain"]["real"]["mean_true"] = -.5
        with self.assertRaisesRegex(ValueError,"gain sign"):
            r.study(self.doc,self.fit)

    def test_recovery_averaging(self):
        a = self.doc["tasks"]["buttons"]
        a["sets"]["recover"]["yn20"]["residual"] += .5
        for k in ("recovery_yn20","loss_yn20"):
            a["paired"][k].update(diff=.5,seeds=[.5]*7)
        with self.assertRaisesRegex(ValueError,"aggregation"):
            r.study(self.doc,self.fit)
        for k in ("recovery","loss"):
            a["paired"][k].update(diff=.1,seeds=[.1]*7)
        r.verify(self.doc)

    def test_training(self):
        self.models["blocks",261270]["models"]["gain"]["steps"] += 1
        with self.assertRaisesRegex(ValueError,"training records"):
            r.appendix(self.doc,self.fit,self.models)

    def test_verdict(self):
        self.assertIn("未获支持",r.study(self.doc,self.fit))
        self.assertIn("261276",r.appendix(self.doc,self.fit,self.models))
        self.doc["decisions"]["tracking"]=True
        with self.assertRaisesRegex(ValueError,"verdict"):
            r.study(self.doc,self.fit)

    def test_wrong_count(self):
        self.doc["tasks"]["blocks"]["sets"]["track"]["x20"]["count"] -= 1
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
        self.assertIn("V1.4",page)
        self.assertNotIn("PLOTS",page)
        with self.assertRaisesRegex(ValueError,"cell"):
            r.audit_tables(page.replace("<td>","<td>x",1),[md,extra])
