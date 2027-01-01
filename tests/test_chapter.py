import unittest
import numpy as np

from herbrec.data.chapter_index import centers, resolve
from herbrec.models.chapter_model import corrected, log_effect
from herbrec.experiments.chapter_experiment import fast_metric
from herbrec.evaluation.evaluation import record_f1


class ChapterTests(unittest.TestCase):
    def test_centers_require_consensus(self):
        lookup=centers({'a':[85,90,94,98,9900], 'b':[1,2,3], 'c':[10,60,5001,6000]})
        self.assertEqual(lookup,{'a':94})
        self.assertEqual(resolve('a',None,lookup),(94,'imputed'))
        self.assertEqual(resolve('a',96,lookup),(96,'observed'))
        self.assertEqual(resolve('a',9000,lookup),(94,'outlier'))
        self.assertEqual(resolve('c',None,lookup),(None,'missing'))

    def test_fast_metric_including_ties(self):
        rng=np.random.default_rng(8)
        for n in [6,8,805]:
            s=rng.integers(0,5,(70,n)).astype(np.float32)
            y=(rng.random(s.shape)<.2).astype(np.float32)
            self.assertAlmostEqual(fast_metric(s,y),float(record_f1(s,y).mean()))

    def test_no_region_no_update(self):
        x=np.ones((80,2),np.float32)
        y=np.ones((80,6),np.float32)
        q=x[:3]
        g,c=log_effect(x,y,np.ones(80),np.ones(80),q)
        self.assertFalse(g.any() or c.any())
        ref=np.full((3,6),1/6)
        settings={'index':1.,'global':.5,'residual':.3,'frequency':.5}
        np.testing.assert_array_equal(corrected((ref,ref,g,c,g),settings),ref)

    def test_change_direction(self):
        w=np.ones(100,np.float32)
        x=w[:,None]
        y=np.zeros((100,6),np.float32)
        y[:50,1]=.15
        y[50:,0]=.15
        g,c=log_effect(x,y,w,np.repeat([.045,1.],50),x[:1])
        self.assertGreater(g[0,0],0)
        self.assertLess(g[0,1],0)
        self.assertTrue(np.isfinite(c).all())
