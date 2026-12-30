"""Synthetic end-to-end report checks plus numerical tamper detection."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE/"src"),str(HERE/"tests")]
import report18 as r
from test_stats18 import fixture


def inputs():
    doc = fixture()
    doc["score_sha256"] = "0"*64
    def item(d):
        edits = {k:dict(mean=21+i,move=8.,diff=1+i,ci=[i,i+2])
                 for i,k in enumerate(r.EDITS)}
        return dict(n=32,valid=29 if d=="real" else 30,side=32,base=20,
                    edits=edits,contrast=dict(diff=-1,ci=[-2,0]))
    training = dict(heads=126,steps=100800,fruit={d:item(d) for d in r.DOMAINS})
    records = {k:dict(parameters=size,steps=steps,loss=[.1]*(steps//100))
               for k,(_,steps,size) in r.NETWORKS.items()}
    models = {(t,s):dict(models=deepcopy(records)) for t in r.TASK for s in doc["seeds"]}
    return doc,training,models


class TestReport18(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()

    def test_article_tables_and_figures(self):
        doc,training,models = self.data
        tasks = doc["tasks"]
        body = r.study(doc,training)
        extra = r.appendix(doc,training,models)
        self.assertEqual(len(r.PAIRS),42)
        self.assertIn("真机示范|32|29|3|32|-1.000",body)
        self.assertIn("仿真示范|遮物体|210|",body)
        self.assertIn("50,211",body)
        self.assertIn("240° 连续波",extra)
        plots = "".join(r.figure(tasks,k) for k in r.PRIMARY)
        r.audit_figures(plots,tasks)
        with self.assertRaises((ValueError,AssertionError)):
            r.audit_figures(plots.replace('cx="','cx="999',1),tasks)
        if find_spec("markdown_it") is not None:
            page = r.render(body,extra,tasks)
            r.audit_figures(page,tasks)
            r.audit_tables(page,[body,extra])
            with self.assertRaisesRegex(ValueError,"cell"):
                r.audit_tables(page,[body.replace("|32|29|3|","|32|30|2|",1),extra])

    def test_wrong_fruit_effect_or_population(self):
        for key in ("valid","contrast","mean"):
            doc,training,_ = deepcopy(self.data)
            f = training["fruit"]["sim"]
            if key=="valid":
                f[key]=33
            elif key=="mean":
                f["edits"]["background"][key]+=1
            else:
                f[key]["diff"]+=1
            with self.assertRaisesRegex(ValueError,"fruit"):
                r.study(doc,training)

    def test_training_and_contrast_drift(self):
        doc,training,models = deepcopy(self.data)
        models["fruit",261270]["models"]["platt"]["steps"]=200
        with self.assertRaisesRegex(ValueError,"training"):
            r.appendix(doc,training,models)
        doc["tasks"]["buttons"]["sets"]["adaptive"]["p120_wave"]["residual"]+=1
        with self.assertRaisesRegex(ValueError,"paired"):
            r.verify(doc)


if __name__ == "__main__":
    unittest.main()
