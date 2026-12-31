"""Causal clock and adapter tests. Synthetic inputs only, no robot dependencies."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

import bridge21 as b


class Bridge(unittest.TestCase):
    def setUp(self):
        self.sizes = np.full(12,1280,dtype=np.int64)
        self.x = np.zeros((self.sizes.sum(),52),"f")
        self.x[:,0] = np.arange(len(self.x))*.0001
        self.x[:,26:40] = .001
        self.ix = np.arange(2,len(self.x),20)
        self.obs = SimpleNamespace(episode=np.repeat(np.arange(12),64),
                                   objects=np.zeros((768,12,16),"f"),
                                   seconds=np.zeros((768,3)))
        self.obs.seconds[:,-1] = (self.ix%1280+2)/20
        self.obs.objects[:,0,0] = 1
        self.obs.objects[:,0,1] = np.arange(768)*.001

    def make(self):
        return b.window(self.x,self.sizes,self.ix,self.obs,"fruit",1)

    def test_causal_windows(self):
        sample = self.make()
        self.assertEqual(sample["context"].shape,(8,215))
        np.testing.assert_array_equal(sample["fresh"],[1,1,1,0,1,1,1,0])
        self.assertFalse(sample["objects"][[3,7]].any())
        self.assertTrue(np.all(sample["motion"][:,0,0]>0))
        self.assertTrue((sample["context"][:,210:213]==[0,1,0]).all())
        for start in (0,4):
            np.testing.assert_array_equal(sample["objects"][start],sample["objects"][start+2])
        # Withhold all measurements beyond the beginning of the first packet.
        origin = int(np.rint(sample["context"][0,112]*.25/.0001))
        self.x[origin+1:] = 2
        self.obs.objects[self.ix>origin,0,1] = .99
        changed = self.make()
        for key in ("context","objects","motion"):
            np.testing.assert_array_equal(sample[key][0],changed[key][0])
            self.assertFalse(np.array_equal(sample[key][1:],changed[key][1:]))

    def test_invalid_clock_and_scope(self):
        self.obs.seconds[:,-1] += .05
        with self.assertRaisesRegex(ValueError,"clock"):
            self.make()
        self.obs.episode[68] = 0
        with self.assertRaisesRegex(ValueError,"crossed"):
            self.make()
        with self.assertRaisesRegex(ValueError,"scope"):
            b.window(self.x,self.sizes,self.ix,self.obs,"fruit",2)

    def test_inactive_slot(self):
        self.obs.objects[:,7,2] = .5
        with self.assertRaisesRegex(ValueError,"mask"):
            self.make()

    def test_source_integrity(self):
        here = Path(__file__).resolve()
        with self.assertRaisesRegex(ValueError,"drift"):
            b.verify_file(here,"0"*64)
        self.assertEqual(b.verify_file(here,b.digest(here.read_bytes())),here.read_bytes())


if __name__=="__main__":
    unittest.main()
