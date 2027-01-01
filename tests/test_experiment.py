import json
from pathlib import Path
import tempfile
import unittest

from herbrec.experiments import baseline  # 在首次 CUDA 运算前设置确定性计算环境。
import numpy as np
import torch

from herbrec.evaluation.evaluation import blend_scores, predictions, record_f1, top5
from herbrec.evaluation.metrics import f1_at_5
from herbrec.models.multilabel import build_model, direct_features, predict_neural
from herbrec.models.statistical import StatisticalRecommender
from herbrec.training.training import fit_neural


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.features = {11: [0], 22: [0], 33: [1], 44: [2], 55: [1, 0]}
        self.labels = {11: {0, 1}, 22: {2}, 33: {3}, 44: {4}}
        self.train_ids = [11, 22, 33]

    def fit_stat(self, labels=None):
        return StatisticalRecommender().fit(self.features, labels or self.labels,
                                            self.train_ids, 3, 6, weighted=True)

    def test_metric_matches_competition_and_stable_ties(self):
        scores = np.zeros((2, 6), dtype=np.float32)
        scores[1, 5] = 1
        truth = {11: {0, 5}, 22: {4, 5}}
        y = np.zeros_like(scores)
        for row, uid in enumerate(truth):
            y[row, sorted(truth[uid])] = 1
        self.assertEqual(top5(scores)[0].tolist(), [0, 1, 2, 3, 4])
        self.assertAlmostEqual(float(record_f1(scores, y).mean()),
                               f1_at_5(predictions(scores, list(truth)), truth), places=7)

    def test_statistics_excludes_holdout_labels(self):
        model = self.fit_stat()
        changed = dict(self.labels, **{})
        changed[44] = {0, 1, 2, 3, 4, 5}
        other = self.fit_stat(changed)
        np.testing.assert_array_equal(model.predict(self.features, [11, 44, 55]),
                                      other.predict(self.features, [11, 44, 55]))

    def test_weighted_exact_counts_and_unknown_fallback(self):
        model = self.fit_stat()
        expected = np.array([2/7, 2/7, 2/6, 0, 0, 0]) / 2
        np.testing.assert_allclose(model.predict(self.features, [11], exact_smoothing=0)[0],
                                   expected, rtol=1e-6)
        np.testing.assert_allclose(model.predict(self.features, [44])[0], model.prior)
        # 症状顺序不应改变组合匹配或统计分数。
        flipped = {55: [0, 1]}
        np.testing.assert_array_equal(model.predict(self.features, [55]), model.predict(flipped, [55]))

    def test_statistics_safe_roundtrip(self):
        model = self.fit_stat()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'stat.npz'
            model.save(path)
            loaded = StatisticalRecommender.load(path)
            np.testing.assert_array_equal(model.predict(self.features, [11, 44, 55]),
                                          loaded.predict(self.features, [11, 44, 55]))

    def test_fusion_scale_invariance_and_endpoints(self):
        stat = np.array([[1, 4, 0, 0, 0, 1]], dtype=np.float32)
        neural = np.array([[3, 1, 1, 0, 0, 0]], dtype=np.float32)
        np.testing.assert_allclose(blend_scores(stat, neural, .4),
                                   blend_scores(stat * 100, neural * .01, .4), rtol=1e-6)
        np.testing.assert_array_equal(top5(blend_scores(stat, neural, 0)), top5(stat))
        np.testing.assert_array_equal(top5(blend_scores(stat, neural, 1)), top5(neural))

    def test_best_checkpoint_is_selected_by_validation_f1(self):
        torch.set_num_threads(1)
        x = torch.from_numpy(direct_features(self.features, [11, 22, 33, 44], 3))
        y = torch.zeros((4, 6))
        for row, uid in enumerate([11, 22, 33, 44]):
            y[row, sorted(self.labels[uid])] = 1
        sn, hn = torch.zeros((3, 512)), torch.zeros((6, 512))
        config = {'name': 'test_linear', 'kind': 'linear', 'lr': .01, 'f1_weighted': True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            checkpoint = fit_neural(config, x, y, [0, 1, 2], [3], sn, hn, 2026, 2, 4, 2, path)
            history = json.loads((path / 'test_linear_history.json').read_text())
            expected = max(history, key=lambda row: row['val_f1_at_5'])
            self.assertEqual(checkpoint['best_epoch'], expected['epoch'])
            model = build_model(config, sn, hn)
            model.load_state_dict(torch.load(path / 'test_linear.pt', weights_only=True)['state_dict'])
            actual = record_f1(predict_neural(model, x, [3], 2), y[[3]].numpy()).mean()
            self.assertAlmostEqual(float(actual), checkpoint['val_f1_at_5'])
            self.assertTrue(all(t.device.type == 'cpu' for t in checkpoint['state_dict'].values()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_direct_model_cpu_cuda_consistency(self):
        torch.manual_seed(2026)
        config = {'kind': 'mlp', 'hidden_dim': 8}
        model = build_model(config, torch.zeros((3, 512)), torch.zeros((6, 512))).eval()
        x = torch.from_numpy(direct_features(self.features, [11, 55], 3))
        with torch.inference_mode():
            expected = model(x)
            actual = model.to('cuda')(x.to('cuda')).cpu()
        torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()
