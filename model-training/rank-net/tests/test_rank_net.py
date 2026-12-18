"""Regression checks for the shared per-level ranking tails."""

import sys
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


RANK_NET_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RANK_NET_ROOT.parent / "concat-latent-space"))

from generate_levels import available_models, restore_model


class RankNetTests(unittest.TestCase):
    def test_rank_net_variants_share_one_scoring_tail_and_preserve_the_vae(self):
        models = available_models()
        for architecture in (3, 4):
            for suffix in ("", "_staged_fixed_kl", "_staged_linear_kl"):
                original_version = f"model_arch_{architecture}_crop16_softmax_weighted{suffix}"
                version = original_version + "_rank_net"
                with self.subTest(version=version):
                    module = models[version]
                    torch.manual_seed(42)
                    original = models[original_version].PairwiseCNNVAE()
                    torch.manual_seed(42)
                    net = module.PairwiseCNNVAE()
                    for key, value in original.state_dict().items():
                        if not key.startswith("fc_tail."):
                            torch.testing.assert_close(net.state_dict()[key], value)

                    shapes = [(layer.in_features, layer.out_features) for layer in net.fc_tail
                              if isinstance(layer, nn.Linear)]
                    self.assertEqual(shapes, [(32, 64), (64, 32), (32, 1)])
                    expected = [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
                    if architecture == 4:
                        expected = [nn.Linear, nn.ReLU, nn.Dropout,
                                    nn.Linear, nn.ReLU, nn.Dropout, nn.Linear]
                    self.assertEqual([type(layer) for layer in net.fc_tail], expected)
                    dropout = [layer.p for layer in net.fc_tail if isinstance(layer, nn.Dropout)]
                    self.assertEqual(dropout, [] if architecture == 3 else [0.2, 0.2])
                    self.assertEqual(sum(p.numel() for p in net.parameters()), 1_115_543)

                    checkpoint = {
                        "model_state_dict": net.state_dict(),
                        "config": {"architecture": module.architecture_metadata()},
                    }
                    restored = restore_model(checkpoint, torch.device("cpu"))
                    self.assertFalse(restored.training)
                    z_a, z_b = torch.randn(3, 32), torch.randn(3, 32)
                    with torch.no_grad():
                        forward = restored.preference_logits(z_a, z_b)
                        reverse = restored.preference_logits(z_b, z_a)
                        self.assertEqual(forward.shape, (3,))
                        torch.testing.assert_close(forward, restored.score_latent(z_a)
                                                   - restored.score_latent(z_b))
                        torch.testing.assert_close(reverse, -forward)
                        torch.testing.assert_close(torch.sigmoid(forward) + torch.sigmoid(reverse),
                                                   torch.ones_like(forward))

    def test_ranking_loss_backpropagates_through_both_scores(self):
        for architecture in (3, 4):
            version = f"model_arch_{architecture}_crop16_softmax_weighted_rank_net"
            with self.subTest(version=version):
                net = available_models()[version].PairwiseCNNVAE().eval()
                with torch.no_grad():
                    for layer in net.fc_tail:
                        if isinstance(layer, nn.Linear):
                            layer.weight.fill_(0.01)
                            layer.bias.zero_()
                z_a = torch.ones(2, 32, requires_grad=True)
                z_b = torch.full((2, 32), 2.0, requires_grad=True)
                target = torch.ones(2)
                logits = net.preference_logits(z_a, z_b)
                loss = F.binary_cross_entropy_with_logits(logits, target)
                torch.testing.assert_close(loss, F.binary_cross_entropy(logits.sigmoid(), target))
                loss.backward()
                self.assertTrue((z_a.grad < 0).all())
                self.assertTrue((z_b.grad > 0).all())
                self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) > 0
                                    for p in net.fc_tail.parameters()))


if __name__ == "__main__":
    unittest.main()
