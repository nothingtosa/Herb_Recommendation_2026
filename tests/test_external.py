import unittest
import numpy as np

from herbrec.data.external_extract import matcher
from herbrec.experiments.external_experiment import adapted, external_table


class ExternalTests(unittest.TestCase):
    def test_terms(self):
        symptoms=matcher({'头痛':1,'心悸':2,'咳嗽':3},{'头疼':'头痛'},True)
        self.assertEqual(symptoms('无明显咳嗽，头疼，头痛，否认心悸'),(1,))

    def test_herbs(self):
        herbs=matcher({'甘草':1,'炙甘草':2,'白术':3,'桃':4},{})
        self.assertEqual(herbs('甘草汤，炙甘草（炒）３克、白术5g，桃2枚，甘草汤煎10分钟'),(2,3))

    def test_no_external_support(self):
        table=external_table([([0],[0,1,2])],2,6)
        q=np.eye(2,dtype=np.float32)
        ref=np.full((2,6),1/6,dtype=np.float32)
        for change in adapted(q,q,table,ref).values():
            np.testing.assert_allclose(change[1],0.)
            self.assertTrue(np.isfinite(change).all())
            self.assertTrue((ref+change>=0).all())
