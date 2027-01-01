import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from herbrec.experiments import baseline
from herbrec.experiments.oof_experiment import folds
from herbrec.models.retrieval import PrescriptionRetriever
from herbrec.models.stacking import experts,gate_features,AdaptiveGate,rank_features,CandidateRanker,rank_predict


class OOFTests(unittest.TestCase):
    def test_folds_cover_once_and_exclude_prediction_ids(self):
        ids=[2,5,9,13,20,24,35]
        groups=folds(ids,42)
        self.assertEqual(sorted(u for g in groups for u in g),ids)
        for g in groups:
            train=set(ids)-set(g)
            self.assertFalse(train&set(g))
        self.assertEqual(groups,folds(ids,42))

    def test_retrieval_holdout_labels_and_safe_roundtrip(self):
        f={1:[0],2:[1],3:[0,1],4:[2]}; y={1:{0},2:{1},3:{2},4:{3}}
        names=np.eye(3,dtype=np.float32)
        a=PrescriptionRetriever().fit(f,y,[1,2],names,6)
        y[3]={4,5};y[4]={0,1}
        b=PrescriptionRetriever().fit(f,y,[1,2],names,6)
        expected=a.predict(f,[3,4])[0]
        np.testing.assert_array_equal(expected,b.predict(f,[3,4])[0])
        self.assertTrue(np.isfinite(expected).all())
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'r.npz';a.save(path)
            np.testing.assert_array_equal(expected,PrescriptionRetriever.load(path).predict(f,[3,4])[0])

    def test_gate_shape_normalized_and_no_target_input(self):
        p=experts([np.ones((3,8),np.float32),np.eye(3,8,dtype=np.float32)+.1,np.ones((3,8),np.float32)])
        context=gate_features(p,np.array([0,1,10]),np.ones(3),np.ones(3))
        model=AdaptiveGate()
        score=model(torch.from_numpy(context),torch.from_numpy(p))
        self.assertEqual(tuple(score.shape),(3,8))
        torch.testing.assert_close(score.sum(1),torch.ones(3))

    def test_reranking_zero_strength_preserves_top5_and_candidates(self):
        rng=np.random.default_rng(42)
        p=experts([rng.random((4,60),dtype=np.float32) for _ in range(3)])
        context=np.zeros((4,9),np.float32);base=p.mean(1)
        data=rank_features(p,context,base)
        self.assertEqual(data[1].shape,(4,50,10))
        scores=rank_predict(CandidateRanker(60),data,0,60,'cpu')
        np.testing.assert_array_equal(np.argsort(-base,axis=1)[:,:5],np.argsort(-scores,axis=1)[:,:5])
        self.assertTrue(all(len(set(row))==50 for row in data[0]))


if __name__=='__main__':
    unittest.main()
