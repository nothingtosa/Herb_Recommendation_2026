from pathlib import Path
import tempfile
import unittest

from herbrec.experiments import baseline
import numpy as np
import torch

from herbrec.models.advanced_models import cooccurrence_graph
from herbrec.models.multilabel import build_model
from herbrec.evaluation.evaluation import paired_bootstrap_delta


class AdvancedModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        self.sn, self.hn = torch.randn(4, 512), torch.randn(8, 512)
        self.config = {'kind': 'attention_graph', 'hidden_dim': 16, 'attention_dim': 8,
                       'heads': 2, 'graph_dim': 8, 'dropout': .1, 'min_support': 2}
        self.inputs = torch.tensor([[1, 2, 0, 0], [3, 0, 0, 0], [1, 2, 0, 0], [3, 0, 0, 0]])
        self.targets = torch.zeros(4, 8)
        self.targets[:2, :2] = 1
        self.targets[2:, 2:4] = 1

    def test_graph_support_normalization_and_isolated_nodes(self):
        graph = cooccurrence_graph(self.targets, min_support=2, top_k=2)
        self.assertTrue(torch.isfinite(graph).all())
        torch.testing.assert_close(graph.sum(dim=1), torch.ones(8))
        self.assertGreater(graph[0, 1], 0)
        self.assertEqual(graph[0, 2], 0)
        torch.testing.assert_close(graph[7], torch.eye(8)[7])
        torch.testing.assert_close(cooccurrence_graph(self.targets, min_support=3), torch.eye(8))

    def test_attention_order_and_padding_invariance(self):
        model = build_model(self.config, self.sn, self.hn).eval()
        model.initialize_training(self.inputs, self.targets)
        rearranged = self.inputs[:, [3, 1, 0, 2]]
        padded = torch.cat([self.inputs, torch.zeros(4, 3, dtype=torch.long)], dim=1)
        with torch.inference_mode():
            expected = model(self.inputs)
            torch.testing.assert_close(model(rearranged), expected, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(model(padded), expected, rtol=1e-5, atol=1e-6)

    def test_graph_and_seen_mask_use_only_supplied_training_records(self):
        model = build_model(self.config, self.sn, self.hn)
        model.initialize_training(self.inputs[:2], self.targets[:2])
        expected = cooccurrence_graph(self.targets[:2], min_support=2)
        torch.testing.assert_close(model.adjacency, expected)
        self.assertFalse(model.set_encoder.seen[4].item())
        self.assertFalse(model.set_encoder.seen[0].item())
        self.assertTrue(model.set_encoder.seen[1].item())
        # 构建训练图后修改未传入的标签，不应影响已拟合图。
        self.targets[2:] = 1
        torch.testing.assert_close(model.adjacency, expected)

    def test_safe_checkpoint_restores_graph_and_unseen_behavior(self):
        model = build_model(self.config, self.sn, self.hn).eval()
        model.initialize_training(self.inputs[:2], self.targets[:2])
        unknown = torch.tensor([[4, 0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            torch.save({'config': self.config, 'state_dict': model.state_dict()}, path)
            checkpoint = torch.load(path, weights_only=True)
            loaded = build_model(checkpoint['config'], self.sn, self.hn).eval()
            loaded.load_state_dict(checkpoint['state_dict'])
            with torch.inference_mode():
                torch.testing.assert_close(model(unknown), loaded(unknown))
            self.assertFalse(loaded.set_encoder.seen[4].item())

    def test_paired_comparison_identical_predictions_have_zero_interval(self):
        scores = np.arange(32, dtype=np.float32).reshape(4, 8)
        result = paired_bootstrap_delta(scores, scores, self.targets.numpy(), samples=100)
        self.assertEqual(result['mean_delta'], 0)
        self.assertEqual(result['ci95'], [0, 0])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_all_advanced_models_cuda_backward_and_cpu_inference(self):
        torch.use_deterministic_algorithms(True)
        for kind in ['attention', 'graph', 'attention_graph']:
            config = dict(self.config, kind=kind)
            model = build_model(config, self.sn, self.hn).cuda()
            inputs = self.inputs.cuda() if kind != 'graph' else torch.randn(4, 5, device='cuda')
            model.initialize_training(inputs, self.targets.cuda())
            logits = model(inputs)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, self.targets.cuda())
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            model.eval()
            with torch.inference_mode():
                expected = model(inputs).cpu()
                actual = model.cpu()(inputs.cpu())
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
