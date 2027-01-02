"""Exercise the output path with synthetic inputs before running any paid stage."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import flow
import report25
from data22 import FOLDS
from scope25 import PLAN, VERSIONS
from stats25 import ARMS, VIEWS, compare
from score25 import evaluate


class Tables(unittest.TestCase):
    def test_report_contract(self):
        diag = dict(quality={},frames=528,history=dict(adjacent=0,demo=0,issued_demo=0,native=0,confirmed=0))
        doc = dict(tasks={},decisions={k:False for k in PLAN["hypotheses"]},score_sha256="0"*64)
        for t,seeds in VERSIONS.items():
            for tag in FOLDS:
                diag["quality"][t+"_"+tag] = dict(episodes=1,active=0,counts=[[0]*3]*3,
                    moving=[0]*3,frames=11,agreed=0,points=[0]*4,visibility=[0]*4,contact=[0]*3,zone=[0]*3)
            x = np.broadcast_to(np.arange(6.)[None,:,None,None,None],(len(seeds),6,3,24,16))
            p = compare(dict(goal=x,packet=x))
            y = dict(real_check_y=np.zeros((384,3,6)),real_check_mask=np.zeros((384,3,6),bool))
            q = dict(E_prob=np.zeros((384,3,3)),E_delta=np.zeros((384,3,6)))
            r = evaluate(y,[q],"E")
            head = dict(conflicts=[[0]*3]*4,corrections=[[0]*3]*4,cos=dict(E=[0.]*len(seeds)))
            doc["tasks"][t] = dict(paired=p,scores={k:dict.fromkeys(VIEWS,[0]*3) for k in ("goal","packet")},
                heads=dict.fromkeys(VIEWS,head),relation={v:dict.fromkeys(ARMS,r) for v in ("motion","joint")})
        a,b = report25.build(doc,diag)
        page = report25.render(a,b,doc)
        self.assertGreater(report25.verify_page(page,a,b,doc),3000)
        with self.assertRaises(Exception):
            report25.verify_page(page.replace("<td>积木","<td>水果",1),a,b,doc)
