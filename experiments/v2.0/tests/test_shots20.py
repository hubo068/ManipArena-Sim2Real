"""Synthetic V2.0 few-shot authority and timebase regressions. No real media."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE/"src"),*[str(HERE.parent/v/"src") for v in ("v1.9","v1.3","v1.2","v1.1")]]
import shots20 as s


class Shots(unittest.TestCase):
    def test_trajectory_complement(self):
        import hashlib
        pool = list(range(12,142,2))
        sequence = sorted(pool,key=lambda i:hashlib.sha256(("7/blocks/real/"+str(i)).encode()).digest())
        check = sequence[4::5]
        fit = s.fit_ids("blocks",pool,check,7,5)
        self.assertEqual(fit,[x for x in sequence if x not in check])
        self.assertTrue(set(fit).isdisjoint(check))
        for bad in (check[:-1],check[::-1],check+[fit[0]]):
            with self.assertRaises(ValueError):
                s.fit_ids("blocks",pool,bad,7,5)
        with self.assertRaises(ValueError):
            s.fit_ids("blocks",pool+[pool[0]],check,7,5)

    def test_roster_denied_before_decode(self):
        with patch.object(s,"roster",side_effect=ValueError("denied")), \
                patch.object(s.tracks,"decode") as decode:
            with self.assertRaises(ValueError):
                s.create("blocks",Path("unused"))
            decode.assert_not_called()

    def test_midpoints_and_local_clock(self):
        sizes = np.arange(84,144,dtype=np.int64)
        ids = list(range(1000,1060))
        rec = s.select(ids,sizes)
        self.assertEqual(rec["rows"].shape,(768,))
        self.assertTrue((np.diff(rec["rows"])>0).all())
        for j,k in enumerate(range(2,60,5)):
            span = slice(j*64,(j+1)*64)
            self.assertTrue((rec["episode"][span]==ids[k]).all())
            y = rec["frame"][span]
            self.assertTrue(np.array_equal(rec["rows"][span],y-2+sizes[:k].sum()))
            self.assertTrue((rec["lengths"][span]==sizes[k]+23).all())
            self.assertTrue((y>=2).all() and (y+20<sizes[k]+22).all())
        sizes[2] = 83
        with self.assertRaises(ValueError):
            s.select(ids,sizes)
        with self.assertRaises(ValueError):
            s.select(ids[:-1],sizes)

    def test_features_only(self):
        n = 768
        rec = s.select(list(range(12)),np.full(12,100,np.int64))
        x = dict(**rec,tracks=np.zeros((n,3,12,16),"f"),boxes=np.zeros((n,3,12,4),"f"),
                 baseline=np.zeros((n,3,192),"f"),static=np.zeros((n,12),"f"),
                 motion=np.zeros((n,12),"f"),links=np.full((n,2,12),-1,np.int8),version="synthetic")
        s.verify(x,rec)
        with self.assertRaises(ValueError):
            s.verify(dict(x,future=np.ones(n)),rec)
        with self.assertRaises(ValueError):
            s.verify(dict(x,episode=x["episode"][::-1]),rec)
        x["motion"][0,1] = 1.
        with self.assertRaises(ValueError):
            s.verify(x,rec)
        x["baseline"][0,2,0] = .5
        with self.assertRaises(ValueError):
            s.verify(x,rec)
