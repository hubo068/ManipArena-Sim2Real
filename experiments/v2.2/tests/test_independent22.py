"""Synthetic pack corruption tests. No training data or checkpoints."""
import importlib.util
from pathlib import Path
import sys
from unittest import TestCase, mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import independent22 as audit
import object22


def fixture(sim=True, detector=False):
    n = 79
    t = np.linspace(6,n-21,16,dtype=int)//2*2
    wrist = np.union1d(t-2,t)
    x = np.arange(n,dtype=float)[:,None]*np.arange(1,29)[None,:]*.002
    # Nonzero, constant roll and pitch; only yaw changes in global axes.
    x[:,[3,4,10,11]] = [.2,-.4,-.15,.7]
    x[:,20] = x[:,6]
    x[:,27] = x[:,13]
    action = x[np.minimum(np.arange(n)+1,n-1),:14]
    cache = dict(x=x,action=action,t=t,wrist_at=wrist,
                 leftImg=np.zeros((len(wrist),90,120,3),np.uint8),
                 rightImg=np.zeros((len(wrist),90,120,3),np.uint8),
                 faceImg=np.zeros(((n+1)//2,90,160,3),np.uint8))
    img = cache["faceImg"]
    if detector:
        for i,frame in enumerate(img):
            frame[10:20,i:i+10,0] = 250
            frame[60:80,80:100,2] = 255
        found = object22.extract(img)
        obj,ids = found["object"],found["ids"]
    else:
        # Two tracks exchange rank. A later track replaces the missing ID.
        obj = np.zeros((len(img),4,8),np.float32)
        ids = np.full((len(img),4),-1,np.int32)
        for i in range(len(obj)):
            ids[i,:2] = [0 if i<10 else 2,1]
            obj[i,:2,0] = 1
            obj[i,:2,1:3] = [[i/100,.1],[.8,.9-i/100]]
            if i%2:
                ids[i,:2] = ids[i,1::-1]
                obj[i,:2] = obj[i,1::-1]

    def label(h):
        target = x[t[:,None]+h,:14].reshape(16,len(h),2,7)
        y = target-x[t,:14].reshape(16,1,2,7)
        base,span = (4.5,2.6) if sim else (2.8,1.28)
        y[...,6] = (base-target[...,6])/span
        return y.astype(np.float32)

    relation = [[object22.future(obj,ids,i,i+h) for h in (1,5,10)] for i in t//2]
    rel,mask = np.asarray(relation).transpose(2,0,1,3)
    pack = dict(sim=np.array(sim),sg=label([2,10,20]),packet=label(np.arange(1,6)),
                history=action[t[:,None]+np.arange(-5,0)].copy(),
                q=x[t-int(sim)][:,np.r_[14:20,21:27]],objects=obj.copy(),ids=ids.copy(),
                rel=rel,mask=mask)
    return cache,pack,dict(object=obj,ids=ids)


class TestIndependent22(TestCase):
    def check_mutations(self, changes):
        for field,index in changes:
            with self.subTest(field=field,index=index):
                cache,pack,objects = fixture()
                array = pack[field] if field in pack else cache[field]
                array[index] += 1
                with mock.patch.object(object22,"extract",return_value=objects):
                    with self.assertRaises(ValueError):
                        audit.validate(cache,pack)

    def test_both_domains(self):
        for sim in (False,True):
            cache,pack,objects = fixture(sim)
            with mock.patch.object(object22,"extract",return_value=objects):
                self.assertLess(audit.validate(cache,pack),2e-6)

    def test_physical_corruption(self):
        self.check_mutations([("sg",(2,0,0,0)),("sg",(3,1,1,3)),
                              ("packet",(1,4,1,6)),("packet",(2,1,0,5))])

    def test_future_and_wrong_joint(self):
        for name in ("q","history"):
            cache,pack,objects = fixture()
            t = cache["t"]
            if name=="q":
                pack["q"][:] = cache["x"][t][:,np.r_[14:20,21:27]]
            else:
                pack["history"][:,-1] = cache["action"][t]
            with mock.patch.object(object22,"extract",return_value=objects):
                self.assertRaises(ValueError,audit.validate,cache,pack)

    def test_source_corruption(self):
        self.check_mutations([("action",(30,2)),("wrist_at",0),("t",5),("x",(33,20))])

    def test_identity_and_relation(self):
        self.check_mutations([("ids",(2,1)),("objects",(3,0,2)),("rel",(2,2,9)),
                              ("mask",(3,0,8)),("mask",(2,2,7))])

    def test_rgb_replay(self):
        if importlib.util.find_spec("cv2") is None:
            self.skipTest("OpenCV not installed")
        cache,pack,_ = fixture(detector=True)
        self.assertLess(audit.validate(cache,pack),2e-6)
        cache["faceImg"][4] = 0
        self.assertRaises(ValueError,audit.validate,cache,pack)
