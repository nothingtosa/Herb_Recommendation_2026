import unittest

import numpy as np
import torch

from herbrec.experiments.domain_validation import grouped_split
from herbrec.evaluation.evaluation import record_f1
from herbrec.models.formula_experts import adapt_gate, contributions, expert_scores


class DomainTests(unittest.TestCase):
    def test_grouped_split(self):
        ids = list(range(120))
        labels = {i: {i // 3, 100} for i in ids}
        parts = grouped_split(ids, labels, np.ones(len(ids)), 12)
        self.assertEqual(sorted(sum(parts.values(), [])), ids)
        self.assertEqual(sum(len({frozenset(labels[i]) for i in p}) for p in parts.values()), 40)
        self.assertTrue(all(parts.values()))

    def test_contributions_match_metric(self):
        y = torch.tensor([[1., 1., 1., 0., 0., 1.], [0., 0., 1., 0., 1., 0.]])
        scores = np.arange(12).reshape(2, 6)
        np.testing.assert_allclose(contributions(y)[:, 1:].sum(1), record_f1(scores, y.numpy()))

    def test_no_shift(self):
        gate = torch.tensor([[.9, .1], [.2, .8]])
        torch.testing.assert_close(adapt_gate(gate, gate.mean(0)), gate)

    def test_expert_normalization_and_label_isolation(self):
        features = {i: [i%2] for i in range(12)}
        features[10] = [2, 1]
        features[11] = [1, 2]
        labels = {i: {i%2, i%3+2} for i in range(10)}
        train = sorted(labels)
        bank, info = expert_scores(features, labels, train, [10, 11], 3, 6, 'cpu', k=2)
        self.assertEqual(sum(info['sizes']), 10)
        for values in bank.values():
            np.testing.assert_allclose(values.sum(1), 1., atol=1e-6)
            np.testing.assert_allclose(values[0], values[1])
        with self.assertRaises(ValueError):
            expert_scores(features, labels, train, [0, 11], 3, 6, 'cpu', k=2)
        with self.assertRaises(ValueError):
            expert_scores(features, {**labels, 10:{0}}, train, [10, 11], 3, 6, 'cpu', k=2)
