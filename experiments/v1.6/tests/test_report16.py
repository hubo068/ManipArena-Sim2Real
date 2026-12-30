"""Aggregate-only regression tests, no experimental records."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import report16 as r


class TestReport16(unittest.TestCase):
    def setUp(self):
        self.doc = dict(tasks={}, decisions=dict.fromkeys(r.PRIMARY,False),
                        bootstrap=4000,bootstrap_seed=261285,score_sha256="a"*64,seeds=list(range(261270,261277)))
        self.fit = dict(tasks={}, heads=63, steps=100800)
        self.models = {}
        for t,(n,m,l) in r.COUNTS.items():
            paired = {}
            for k in r.PAIRS:
                paired[k] = dict(diff=0.,seeds=[0.]*7,ci=[-.2,.2],seed_win=0,
                                 better=0,worse=0,equal=m if k.startswith("sim_") else n if
                                 k in r.GOAL else l,best=0.,worst=0.)
            goals = {d:dict.fromkeys(r.SOURCE,1.) for d in ("real","sim")}
            sets = {c:{k:dict(mean=1.,end=1.,follow=.5,arrival=.5,drift=0. if k in r.CLEAN else .7,residual=0. if k in r.CLEAN else .8,
                              count=7*l,ik=1,caps=0,p95_ms=1.) for k in r.CASE} for c in r.CTRL}
            direction = {d:dict(neutral=.25,positive=.5,brier=.25,accuracy=.5,hist=[0,7*size,0],wins=0)
                         for d,size in (("sim",m),("real",n))}
            domain = dict(diff=0.,seeds=[0.]*7,ci=[-.1,.1])
            self.doc["tasks"][t] = dict(real_n=n,sim_n=m,loop_n=l,sets=sets,goals=goals,
                                        paired=paired,direction=direction,domain=domain,image_domain=domain.copy())
            for i in self.doc["seeds"]:
                self.models[t,i] = dict(models={k:dict(parameters=13 if k=="finite" else 8966,
                    steps=800 if k=="finite" else 2000,loss=[.1]*(2 if k=="finite" else 5))
                    for k in ("finite","pair","kine")})

    def test_histogram(self):
        self.doc["tasks"]["blocks"]["direction"]["real"]["hist"][0] = 1
        with self.assertRaisesRegex(ValueError,"histogram"):
            r.study(self.doc,self.fit)

    def test_false_wins(self):
        self.doc["tasks"]["blocks"]["direction"]["real"]["wins"] = 1
        with self.assertRaisesRegex(ValueError,"wins"):
            r.study(self.doc,self.fit)

    def test_domain_sign(self):
        for a in self.doc["tasks"].values():
            a["goals"]["real"]["visual"] = 1.5
            for k in ("visual_d","visual_shuffle","visual_blank"):
                a["paired"][k].update(diff=.5,seeds=[.5]*7,ci=[.3,.7])
            a["domain"].update(diff=-.5,seeds=[-.5]*7,ci=[-.7,-.3])
            a["image_domain"].update(diff=-.5,seeds=[-.5]*7,ci=[-.7,-.3])
        text = r.study(self.doc,self.fit)
        self.assertIn("视觉相对置零的表现比仿真差",text)
        a["domain"].update(diff=.5,seeds=[.5]*7)
        with self.assertRaisesRegex(ValueError,"domain order"):
            r.study(self.doc,self.fit)

    def test_recovery_averaging(self):
        a = self.doc["tasks"]["buttons"]
        a["sets"]["kine"]["slew_wave"]["residual"] += .5
        for k in ("recovery_slew_wave","recovery_pair_slew_wave"):
            a["paired"][k].update(diff=.5,seeds=[.5]*7)
        with self.assertRaisesRegex(ValueError,"aggregation"):
            r.study(self.doc,self.fit)
        for k in ("recovery","recovery_pair"):
            a["paired"][k].update(diff=.125,seeds=[.125]*7)
        r.verify(self.doc)

    def test_drift_is_separate(self):
        a = self.doc["tasks"]["fruit"]
        a["sets"]["kine"]["wave"]["drift"] += .5
        for k in ("drift_wave","drift_pair_wave"):
            a["paired"][k].update(diff=.5,seeds=[.5]*7)
        with self.assertRaisesRegex(ValueError,"aggregation"):
            r.verify(self.doc)
        for k in ("drift","drift_pair"):
            a["paired"][k].update(diff=.125,seeds=[.125]*7)
        r.verify(self.doc)

    def test_denominator_and_sign(self):
        self.assertEqual((len(r.SOURCE),len(r.PAIRS),len(r.PRIMARY)),(14,42,8))
        for a in self.doc["tasks"].values():
            a["goals"]["real"]["finite"] -= .25
            for k in ("finite_direction","finite_d","finite_quarter"):
                a["paired"][k].update(diff=-.25,seeds=[-.25]*7,ci=[-.5,-.1],seed_win=7)
        self.doc["decisions"].update(finite_direction=True,finite_d=True)
        self.assertIn("有限步方向头−原 D|支持",r.study(self.doc,self.fit))
        self.doc["tasks"]["fruit"]["paired"]["finite_d"]["ci"][-1]=0
        with self.assertRaisesRegex(ValueError,"verdict"):
            r.verify(self.doc)

    def test_clean_slew_mismatch(self):
        self.doc["tasks"]["fruit"]["sets"]["pair"]["slew"]["residual"] = .1
        with self.assertRaisesRegex(ValueError,"clean reference"):
            r.verify(self.doc)

    def test_clean_averaging(self):
        a = self.doc["tasks"]["buttons"]
        a["sets"]["kine"]["slew"]["mean"] += .5
        with self.assertRaisesRegex(ValueError,"aggregation"):
            r.verify(self.doc)
        for k in ("tracking","tracking_pair"):
            a["paired"][k].update(diff=.25,seeds=[.25]*7)
        r.verify(self.doc)

    def test_training(self):
        self.models["blocks",261270]["models"]["finite"]["steps"] += 1
        with self.assertRaisesRegex(ValueError,"training records"):
            r.appendix(self.doc,self.fit,self.models)

    def test_verdict(self):
        self.assertIn("未获支持",r.study(self.doc,self.fit))
        self.assertIn("261276",r.appendix(self.doc,self.fit,self.models))
        self.doc["decisions"]["tracking"]=True
        with self.assertRaisesRegex(ValueError,"verdict"):
            r.study(self.doc,self.fit)

    def test_wrong_count(self):
        self.doc["tasks"]["blocks"]["sets"]["pair"]["wave"]["count"] -= 1
        with self.assertRaisesRegex(ValueError,"branch"):
            r.study(self.doc,self.fit)

    def test_wrong_sign(self):
        self.doc["tasks"]["fruit"]["goals"]["real"]["shuffle"] = 1.5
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
        self.assertIn("V1.6",page)
        self.assertNotIn("PLOTS",page)
        with self.assertRaisesRegex(ValueError,"cell"):
            r.audit_tables(page.replace("<td>","<td>x",1),[md,extra])
