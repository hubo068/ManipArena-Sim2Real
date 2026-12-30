"""Synthetic point and paired transition checks without archived images."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE/"src"),*[str(HERE.parent/v/"src") for v in ("v1.9","v1.3","v1.2","v1.1")]]
import appearance20 as a


class Appearance(unittest.TestCase):
    def test_current_hit_needs_actual_predecessors(self):
        boxes = np.zeros((3,12,4),"f")
        boxes[2,1] = [.25,.25,.5,.5]
        links = np.full((2,12),-1,np.int8)
        point = ["pear",80,45,160,90]
        links[0,-1] = 2
        self.assertEqual(a.coverage(boxes,links,point),(True,False,False,False))
        links[1,1] = 4
        self.assertEqual(a.coverage(boxes,links,point),(True,False,False,False))
        links[0,4] = 7
        self.assertEqual(a.coverage(boxes,links,point),(True,True,False,False))
        boxes[2] = 0
        self.assertEqual(a.coverage(boxes,links,point),(False,False,False,True))

    def test_pair_not_count_difference(self):
        x = np.zeros((31,3,4),bool)
        x[:4,0,0] = True
        x[3:7,1,0] = True
        x[:,2,3] = True
        result = json.loads(json.dumps(a.paired(x)))
        self.assertEqual((result["light"]["fruit_lost"],result["light"]["fruit_gained"]),(3,3))
        self.assertEqual((result["gray"]["empty"],result["gray"]["fruit_lost"]),(31,4))
        with self.assertRaises(ValueError):
            a.paired(x[:-1])
        x[5,0,1] = True
        with self.assertRaises(ValueError):
            a.paired(x)

    def test_scope_and_clock(self):
        files = a.files()
        self.assertEqual(len(files),len(set(files)))
        self.assertEqual(len([p for p in files if p.parent==a.PANELS]),64)
        with self.assertRaises(ValueError):
            a.extract(np.zeros((4,720,1280,3),"u1"),"original")

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"requires OpenCV for pixel checks")
    def test_rgb_transforms(self):
        rgb = np.array([[[100,200,0],[0,0,250]]],dtype=np.uint8)
        baseline = rgb.copy()
        np.testing.assert_array_equal(a.edit(rgb,"light"),[[[70,140,0],[0,0,175]]])
        g = a.edit(rgb,"gray")
        self.assertTrue(np.all(g==g[:,:,:1]))
        np.testing.assert_array_equal(a.edit(rgb,"original"),baseline)
        with self.assertRaises(ValueError):
            a.edit(rgb,"unknown")
