import unittest
import numpy as np

from herbrec.data.shizhen_extract import extractor
from herbrec.experiments.shizhen_experiment import source_weights, contrast


class DictionaryTests(unittest.TestCase):
    def test_ocr_boundary(self):
        parse = extractor()
        d = {'fields':{'组成':'甘草（用生姜炮制） 白术', '主治':'头痛。81527下一条 咳嗽'}, 'hits':1}
        row=parse(d)
        self.assertEqual(row['number'],81527)
        self.assertEqual(row['literal'],(14,))
        self.assertEqual(row['y'],[22,69])

    def test_not_a_prescription(self):
        self.assertIsNone(extractor()({'fields':{'主治':'头痛'}}))

    def test_region_is_batch_level(self):
        rows=[{'number':k} for k in [1000,50000,88500,None]]
        w=source_weights(rows,list(range(27012)),[27012,27013])
        self.assertGreater(w[2],w[0])
        self.assertAlmostEqual(w[3],.18)
        np.testing.assert_allclose(w,source_weights(rows,list(range(27012)),[27013,27012]))

    def test_no_region_no_change(self):
        x=np.eye(4,dtype=np.float32)
        y=np.ones((4,6),np.float32)
        q=np.ones((1,4),np.float32)
        ref=np.full((1,6),1/6,np.float32)
        change=contrast(x,y,np.ones(4),np.ones(4),q,ref)
        np.testing.assert_array_equal(change,0.)

    def test_no_evidence_is_stable(self):
        x=np.ones((8,2),np.float32)
        x[:,1]=0
        y=np.eye(8,dtype=np.float32)
        ref=np.full((2,8),1/8,np.float32)
        delta=contrast(x,y,np.ones(8),np.repeat([.045,1.],4),np.eye(2),ref)
        np.testing.assert_allclose(delta[1],0.,atol=1.e-7)
        self.assertGreater(delta[0,7],delta[0,0])
