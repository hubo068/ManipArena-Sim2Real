import unittest
from dataclasses import replace
import numpy as np
from interface20 import encode, goal


class Interface(unittest.TestCase):
    def setUp(self):
        self.track = np.zeros((1,3,12,16),"f")
        self.track[0,:,0,0] = 1
        self.track[0,:,0,1] = [.2,.3,.4]
        self.links = np.full((1,2,12),-1,dtype="i")
        self.links[:,:,0] = 0

    def packet(self, sim=False):
        return encode(np.zeros((1,52)),np.array([8]),np.array([12]),np.ones((1,192)),
                      self.track,np.zeros((1,3,12,4)),self.links,sim)

    def test_clock(self):
        real,sim = self.packet(), self.packet(True)
        np.testing.assert_allclose(real.seconds,[[.50,.55,.60]])
        np.testing.assert_allclose(sim.joint_seconds,[.55])
        np.testing.assert_allclose(real.joint_seconds,[.60])
        np.testing.assert_allclose(real.objects[0,0,10:],[1,2,0,1,2,0],atol=1e-6)
        self.assertFalse(real.relation_valid.any())

    def test_missing(self):
        self.links[:,:,0] = -1
        obs = self.packet()
        self.assertFalse(obs.objects[:,:,10:].any())
        self.links[:,:,1] = 0
        with self.assertRaises(ValueError):
            self.packet()

    def test_masks(self):
        state = self.packet()
        other = replace(state,grid=state.grid*.5,objects=state.objects*.5,
                        episode=np.array([19]),seconds=state.seconds+1)
        np.testing.assert_array_equal(state.design("state"),other.design("state"))
        for mode in ("object","grid"):
            self.assertFalse(np.array_equal(state.design(mode),other.design(mode)))
        with self.assertRaises(ValueError):
            state.design("truth")
        np.testing.assert_allclose(goal(np.zeros((1,6)),np.array([[10.,0,0,0,1.,0]])),
                                   [[.4,0,0,0,.1,0]])

    def test_recipes(self):
        from train20 import schedule,batch
        rows0,views0,_ = schedule("A",261270)
        for key,count in zip("ABCDEF",(0,204800,102400,40960,102400,40960)):
            rows,views,sim = schedule(key,261270)
            self.assertEqual(sim.sum(),count)
            np.testing.assert_array_equal(rows,rows0)
            np.testing.assert_array_equal(views,views0)
            if key=="E":
                self.assertTrue(sim[:400].all() and not sim[400:].any())
            if key=="F":
                self.assertTrue(sim[640:].all() and not sim[:640].any())
        class RealOnly:
            episode = np.repeat(np.arange(12),64)
            robot = np.zeros((768,52))
            def design(self,mode):
                return np.zeros((768,247),"f")
        x,y,i,c = batch("A",261270,{"real":(RealOnly(),np.ones((768,6)))})
        self.assertEqual(c["episodes"],dict(real=12,sim=0))
        self.assertTrue((y==10).all() and i.max()<2304 and not x.any())
