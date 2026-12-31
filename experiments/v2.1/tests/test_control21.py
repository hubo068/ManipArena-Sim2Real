"""Synthetic traces for the nested real-count and mixed-data experiment."""
import importlib.util
from pathlib import Path
from unittest.mock import patch
import sys
import unittest

import numpy as np

EX = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fixture20", EX/"v2.0/tests/test_control20.py")
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
sys.path.insert(0,str(EX/"v2.1/src"))
import control21 as c


class Control21(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        simulate,plant,rows,prior,targets = fixture.Control20().build()
        cls.old = c.prior.crossed(simulate,plant,rows,prior,targets)
        cls.goals = {"old"+k:targets[k] for k in c.OLD}
        for j,key in enumerate(c.NEW):
            cls.goals[key] = np.tile(np.array([.015,-.01,.001,.004,.002,.001])*(j+1),(2,1))
        cls.rows = rows

    def inputs(self):
        return (fixture.simulate,fixture.fixture.Plant(),self.rows,
                {k:v.copy() for k,v in self.old.items()},{k:v.copy() for k,v in self.goals.items()})

    def test_reproduction(self):
        sim,plant,rows,old,goals = self.inputs()
        with patch.object(c,"execute",wraps=c.execute) as run:
            replay = c.baseline(sim,plant,rows[0],old,goals["oldA"][0])
        self.assertEqual(run.call_count,2)
        for k in ("pos","cmd"):
            np.testing.assert_array_equal(replay["baseline_"+k],old[k][0,4,:2])
        old["cmd"][0,4,1,-1,0,0] += 1e-6
        with self.assertRaisesRegex(ValueError,"A replay"):
            c.baseline(sim,plant,rows[0],old,goals["oldA"][0])

    def test_grid(self):
        args = self.inputs()
        self.assertEqual(c.SOURCES,tuple("R6 A6 C6 E6 R12 A12 C12 E12 R24 A24 C24 E24 "
                                         "R48 A48 C48 E48 oldA oldB oldC oldE".split()))
        with patch.object(c,"execute",wraps=c.execute) as run:
            z = c.crossed(*args)
        self.assertEqual(run.call_count,64)
        self.assertEqual(z["pos"].shape,(2,20,2,30,2,3))
        self.assertEqual(z["first_xyz"].shape,(2,2,2,3))
        self.assertTrue(z["reused"][:,16:].all() and not z["reused"][:,:16].any())
        for name in c.FIELDS:
            np.testing.assert_array_equal(z[name][:,16:],args[3][name][:,[4,5,6,8],:2])
        self.assertFalse(z["gain"].any())
        self.assertFalse(z["cmd"][:,:,:,:8].any())
        self.assertGreater(z["caps"][:,15].min(),0)
        self.assertEqual(z["caps"][:,0].max(),0)
        for j,source in enumerate(c.SOURCES):
            first = z["cmd"][:,j,0,14]
            step = self.goals[source].reshape(2,2,3)/3
            length = np.linalg.norm(step,axis=-1,keepdims=True)
            np.testing.assert_allclose(first,.5*step/np.maximum(1.,length/.05),atol=1e-10)
        self.assertTrue(np.all(self.rows[0]["main"]["x"][26+np.asarray(c.XYZ)]==.03))

    def test_target_and_metadata(self):
        args = self.inputs()
        first = c.crossed(*args)
        args[3]["d_goal"] += 2.
        args[4]["E24"][1] *= -1
        second = c.crossed(*args)
        mask = np.arange(20)!=11
        for key in ("pos","cmd"):
            np.testing.assert_array_equal(first[key][0],second[key][0])
            np.testing.assert_array_equal(first[key][1,mask],second[key][1,mask])
            self.assertFalse(np.array_equal(first[key][1,11,:,14],second[key][1,11,:,14]))

    def test_order_and_invalid(self):
        data = {"real_"+key:v.copy() for key,v in self.goals.items()}
        data.update(real_rows=np.array([1,0]),real_truth=np.full((2,6),np.nan))
        with self.assertRaisesRegex(ValueError,"origin"):
            c.endpoints(data,self.rows,[0],c.NEW)
        data["real_rows"] = np.array([0,1])
        selected = c.endpoints(data,self.rows,[1],c.NEW)
        self.assertEqual(set(selected),set(c.NEW))
        data["real_R6"][1,2] = np.nan
        with self.assertRaisesRegex(ValueError,"R6"):
            c.endpoints(data,self.rows,[0],c.NEW)
        args = self.inputs()
        args[3]["sign"][0] *= -1
        with self.assertRaisesRegex(ValueError,"origin"):
            c.crossed(*args)

    def test_historical_swap_and_drive(self):
        args = self.inputs()
        args[4]["oldE"][1] *= -1
        with self.assertRaisesRegex(ValueError,"handoff"):
            c.crossed(*args)
        args = self.inputs()
        args[3]["drive"][0,8,1,16,0,0] += 1e-5
        with self.assertRaisesRegex(ValueError,"drive recurrence"):
            c.crossed(*args)


if __name__=="__main__":
    unittest.main()
