"""Fixed contract, feature masks and rendered values, without training or rollouts."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import report19 as r
from test_stats19 import fixture


class ValueTests(unittest.TestCase):
    def test_inputs_and_sign(self):
        import train19 as f
        x = np.ones((8,36),"f")
        for key,n in zip(f.MODELS,(2,12,24,24,36,36)):
            self.assertEqual(f.select(x,key).sum(),8*n)
        d = np.zeros((8,6))
        v = d.copy()
        v[:,1] = .04
        y = f.label(d,v,d)
        np.testing.assert_allclose(y,-2.)
        np.testing.assert_allclose(f.label(d,v,v),2.)
        np.testing.assert_array_equal(f.label(d,d,v),0.)
        np.testing.assert_array_equal(f.select(x,"full"),f.select(x,"sign"))
        np.testing.assert_array_equal(x,1.)
        self.assertEqual(sum(p.numel() for p in f.model(261270).parameters()),1217)

    def test_movement_and_position_isolated(self):
        import train19 as f
        a = np.arange(72).reshape(2,36)
        b = a.copy()
        b[:,24:] += 200
        np.testing.assert_array_equal(f.select(a,"static"),f.select(b,"static"))
        b = a.copy()
        b[:,12:24] += 200
        np.testing.assert_array_equal(f.select(a,"motion"),f.select(b,"motion"))
        b = a.copy()
        b[:,2:] = -100
        np.testing.assert_array_equal(f.select(a,"state"),f.select(b,"state"))

    def test_full_report(self):
        doc = fixture()
        tr = dict(heads=126,steps=100800,tracks={})
        models = {}
        for t,(nr,ns,_) in r.COUNTS.items():
            tr["tracks"][t] = {tag:dict(n=n,episodes=16 if n==1024 else n,
                empty=1,untracked=2,proposals=n,full=n-2,matched=n-1,
                fruit_n=31,fruit_hits=25,fruit_tracks=24,background_hits=2)
                for tag,n in (("new_fit",1024),("new_check",ns),("real_check",nr))}
            for i in doc["seeds"]:
                models[t,i] = dict(fixed=.625,models={k:dict(parameters=1217,steps=800,
                                 loss=[1.]*8) for k in r.GATES})
        paper = r.study(doc,tr)
        extra = r.appendix(doc,tr,models)
        html = r.render(paper,extra,doc["tasks"])
        r.audit_figures(html,doc["tasks"])
        r.audit_tables(html,[paper,extra])
        self.assertEqual(html.count("<svg "),9)
        self.assertIn("66,906",paper)
        doc["tasks"]["fruit"]["paired"]["full_d"]["diff"] += .001
        with self.assertRaises(Exception):
            r.study(doc,tr)
        edited = extra.replace("|1217|","|1218|",1)
        self.assertNotEqual(edited,extra)
        with self.assertRaises(Exception):
            r.audit_tables(html,[paper,edited])
        self.assertNotEqual(html,r.render(paper,extra.replace("261270","261280"),fixture()["tasks"]))
