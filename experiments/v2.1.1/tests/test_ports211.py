"""Offline interface contract and fault injection."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import ports211 as p


class TestPorts(unittest.TestCase):
    def test_coordinates(self):
        wrist = np.zeros((5,14))
        wrist[:,5] = np.pi/2
        wrist[:,[6,13]] = [4.5,1.9]
        tcp = p.pose(wrist,"world_sim",True)
        np.testing.assert_allclose(tcp[0,[0,1,6,7,8,13]],[0,.154,0,.154,0,1],atol=1e-12)
        np.testing.assert_allclose(p.pose(tcp,"world_sim",False),wrist,atol=1e-12)
        self.assertRaises(ValueError,p.pose,wrist,"relative",True)
        self.assertGreater(p.jaw(1.2,"real"),1)

    def test_feedback(self):
        x = np.ones((5,14))
        self.assertRaises(ValueError,p.feedback,x,x,"model")
        self.assertRaises(ValueError,p.feedback,x,None,"issued_tcp")
        z,q = p.feedback(x,x*.7,"issued_tcp")
        np.testing.assert_allclose(q*p.SCALE,.7)
        np.testing.assert_allclose(z[:,14:]*p.DELTA,.3)

    def test_packet(self):
        x = np.zeros((5,14))
        s = np.ones(14)
        self.assertRaises(ValueError,p.decode,x,s,s,"residual")
        self.assertRaises(ValueError,p.decode,x.T,s,s,"absolute")
        self.assertRaises(ValueError,p.decode,x,s,s,"absolute",x)
        np.testing.assert_allclose(p.decode(x,s,s,"residual",x+2),3)

    def test_arrival(self):
        a = np.arange(6)*3
        ix,m = p.history(a,a,12,a*0,0)
        self.assertEqual(ix.tolist(),[1,2,2,3,4])
        self.assertTrue(m.all())
        delayed = a.copy()
        delayed[4] += 1
        ix,m = p.history(a,delayed,12,a*0,0)
        self.assertEqual(ix[-1],3)
        self.assertTrue(m[-1])
        self.assertRaises(ValueError,p.history,a,delayed-1,12,a*0,0)

    def test_gap_reset(self):
        t = np.array([0,3,6,12])
        _,m = p.history(t,t,12,t*0,0)
        self.assertFalse(m[-2])
        _,m = p.history(t,t,12,np.array([0,0,0,1]),1)
        self.assertEqual(m.tolist(),[False]*4+[True])
        self.assertRaises(ValueError,p.history,t,t,12,np.array([0,1,0,1]),1)

    def test_no_future_interpolation(self):
        x = np.zeros((5,14))
        x[1:,0] = np.arange(1,5)*.03
        x[:,4] = 0
        x[:,5] = np.deg2rad([179,-179,-177,-175,-173])
        self.assertRaises(ValueError,p.resample,x,"measured")
        self.assertRaises(ValueError,p.resample,x[:4],"planned")
        y = p.resample(x,"planned")
        np.testing.assert_allclose(y[:,0],np.arange(1,6)*.02)
        self.assertGreater(abs(y[0,5]),3)

    def test_confidence(self):
        x = np.zeros((12,16))
        x[3,0] = 1
        x[3,11] = 1
        p0 = p.slots(x,True)
        self.assertTrue(p0["visible"][3])
        self.assertFalse(p0["velocity"].any() or p0["confidence_valid"].any())
        self.assertFalse(p.slots(x,False)["visible"].any())
        x[1,10] = 1
        self.assertRaises(ValueError,p.slots,x,True)

    def test_subgoal(self):
        x,t = np.zeros((4,4)),np.arange(14.)
        x[:,3] = .5
        self.assertRaises(ValueError,p.right_goal,x,t,[5,10,20,35])
        g = p.right_goal(x,t,[5,30,115,270])
        np.testing.assert_array_equal(g["right_xyz"][3],t[7:10])
        self.assertIsNone(g["left"])
        self.assertIsNone(g["terminal"])
        self.assertEqual(g["seconds"][3],9.)
        self.assertEqual(g["right_closure"][3],.5)
