import unittest

import numpy as np

from herbrec.models.feedback_calibration import calibrate, enrichment, simulate
from herbrec.experiments.target_transfer import transfer


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.x = np.eye(3,dtype=np.float32)[[0,0,1,2,2,2]]
        self.y = np.eye(6,dtype=np.float32)
        self.a = np.tile(np.arange(6,dtype=np.float32),(6,1))
        self.b = self.a[:,::-1]

    def test_equal_prevalence(self):
        for shift in transfer(self.x,self.y,self.x[::-1]).values():
            np.testing.assert_allclose(shift,0.,atol=1.e-6)

    def test_lift_direction(self):
        shift = enrichment(self.x,self.y,self.x[:2])
        self.assertTrue((shift[:2]>0).all())
        self.assertTrue((shift[2:]<0).all())

    def test_identical_submissions(self):
        delta,_ = calibrate(self.y,[self.a,self.a],[.18,.18])
        np.testing.assert_allclose(delta,0.)

    def test_feedback_direction(self):
        delta,_ = calibrate(np.ones_like(self.y)*.01,[self.a,self.b],[.16,.18])
        self.assertGreater(delta[0],0)
        self.assertLess(delta[5],0)
        np.testing.assert_allclose(delta[1:5],0.)

    def test_simulation_excludes_same_formula(self):
        ids = list(range(6))
        labels = {i:{i//2} for i in ids}
        truth = self.y[[0,0,1,1,2,2]]
        def run(y):
            return simulate(self.y,[self.a,self.b],y,ids,labels)
        before = run(truth)
        truth[:2] = self.y[5]
        np.testing.assert_allclose(before[:2],run(truth)[:2])
