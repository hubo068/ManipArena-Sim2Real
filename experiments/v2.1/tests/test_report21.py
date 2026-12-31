"""Check plot integrity and all table widths independently of actual outcomes."""
import unittest
import report21 as r


def fixture():
    cell = dict(count=1,mean=1.,residual=1.,follow=1.,arrival=1.,end=1.,drift=1.,
                p95_ms=1.,ik=0,caps=0)
    point = dict(ci=[-1.,1.],diff=0.,seeds=[0.]*7,seed_win=0,best=0.,worst=0.)
    pairs = {p+k:point for p in r.PREFIXES for k in (*r.PAIRS,*r.INTERACTIONS)}
    initial = {k:1.+i for i,k in enumerate(r.SOURCES)}
    controls = {k:dict.fromkeys(r.CASES,cell) for k in r.SOURCES}
    data = {t:dict(goals=dict(real=initial,sim=initial),real_n=a,sim_n=b,loop_n=c,
                   sets=controls,paired=pairs) for t,(a,b,c) in r.DENOM.items()}
    doc = dict(seeds=list(range(261270,261277)),tasks=data,score_sha256="fixture",
               decisions=dict.fromkeys(r.PRIMARY,False))
    b = dict(future_max=0.,updates=0,action_shape=[12,5,5,14],pred_shape=[12,2,4,96],
             gradients=dict(latent=1.,actor=1.),parameters=dict(core=1,adapters=1,planner=1),
             goal_effect=1.,image_effect=1.,history_effect=1.,rollout_effect=1.,stale=0)
    training = dict(bridge=b,heads=252,snapshots=84,steps=100800)
    models = {}
    for key in r.SOURCES[:16]:
        sim = 51200 if key[0] in "CE" else 0
        real = 102400 if key[0]=="A" else 51200
        models[key] = dict(samples=real+sim,parameters=8134,loss=[.1],
                           episodes=dict(real=int(key[1:]),sim=12 if sim else 0),
                           presentations=dict(real=real,sim=sim))
    records = {(t,i):dict(models=models) for t in r.TASK for i in doc["seeds"]}
    return doc,training,records


class Publication(unittest.TestCase):
    def test_reports(self):
        doc,training,records = fixture()
        body = r.study(doc,training)
        extra = r.appendix(doc,training,records)
        page = r.render(body,extra,doc["tasks"])
        r.audit_figures(page,doc["tasks"])
        self.assertGreater(r.audit_tables(page,[body,extra]),4000)
        with self.assertRaises(ValueError):
            r.audit_figures(page.replace('cx="108"','cx="109"',1),doc["tasks"])

    def test_claim(self):
        doc,training,_ = fixture()
        doc["decisions"]["A48_A6"] = True
        with self.assertRaises(ValueError):
            r.study(doc,training)
