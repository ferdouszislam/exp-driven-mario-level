"""Regression checks for the batch-normalized weighted-softmax variants."""

import sys
import unittest

from torch import nn

from test_weighted_pipelines import TRAINING_ROOT, pipeline

sys.path[:0] = [str(TRAINING_ROOT.parent), str(TRAINING_ROOT)]

from generate_levels import available_models
from staged_training import JOINT, STAGED_FIXED_KL, STAGED_LINEAR_KL


class BatchNormWeightedVariantsTests(unittest.TestCase):
    def test_checkpoint_models_share_the_vae_and_differ_in_hidden_dropout(self):
        models = available_models()
        for architecture in (3, 4):
            for suffix in ("", "_staged_fixed_kl", "_staged_linear_kl"):
                version = f"model_arch_{architecture}_crop16_softmax_weighted{suffix}"
                with self.subTest(version=version):
                    module = models[version]
                    self.assertEqual(module.PairwiseCNNVAE.__module__, module.__name__)
                    net = module.PairwiseCNNVAE()
                    norms = [module.num_features for module in net.modules()
                             if isinstance(module, nn.BatchNorm2d)]
                    self.assertEqual(norms, [32, 64, 128, 128, 128, 64, 32])
                    self.assertEqual(sum(p.numel() for p in net.parameters()), 1_117_591)
                    self.assertFalse(any(isinstance(module, (nn.GroupNorm, nn.LeakyReLU))
                                         for module in net.modules()))
                    shapes = [(layer.in_features, layer.out_features) for layer in net.fc_tail
                              if isinstance(layer, nn.Linear)]
                    self.assertEqual(shapes, [(64, 64), (64, 32), (32, 1)])
                    expected = [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
                    if architecture == 4:
                        expected = [nn.Linear, nn.ReLU, nn.Dropout,
                                    nn.Linear, nn.ReLU, nn.Dropout, nn.Linear]
                    self.assertEqual([type(layer) for layer in net.fc_tail], expected)
                    dropout = [layer.p for layer in net.fc_tail if isinstance(layer, nn.Dropout)]
                    self.assertEqual(dropout, [] if architecture == 3 else [0.2, 0.2])

    def test_each_local_trainer_uses_its_own_schedule(self):
        schedules = (
            ("_softmax_weighted", JOINT, 100, (0, 0)),
            ("_softmax_weighted_staged_fixed_kl", STAGED_FIXED_KL, 150, (75, 0)),
            ("_softmax_weighted_staged_linear_kl", STAGED_LINEAR_KL, 150, (75, 50)),
        )
        for architecture in (3, 4):
            for suffix, mode, epochs, lengths in schedules:
                name = f"model_arch_{architecture}{suffix}"
                with self.subTest(pipeline=name), pipeline(name) as (model, trainer):
                    self.assertIs(trainer.PairwiseCNNVAE, model.PairwiseCNNVAE)
                    self.assertEqual(trainer.run_combination.__module__, trainer.__name__)
                    self.assertEqual(trainer.TRAINING_MODE, mode)
                    args = trainer.parse_args([])
                    self.assertEqual(args.epochs, epochs)
                    self.assertEqual(args.hyperparameters_file.parent, TRAINING_ROOT / name)
                    self.assertEqual(trainer.training_phase_lengths(epochs), lengths)
                    if mode == STAGED_LINEAR_KL:
                        self.check_annealed_schedule(trainer, lengths)

    def check_annealed_schedule(self, trainer, lengths):
        self.assertEqual(trainer.training_phase_lengths(23), (11, 7))
        self.assertEqual(trainer.training_phase_lengths(2), (1, 1))
        target = 1e-4
        for epoch, kl_fraction in ((1, 0), (2, 1 / 49), (49, 48 / 49),
                                   (50, 1), (51, 1), (75, 1), (76, 1), (150, 1)):
            with self.subTest(epoch=epoch):
                ranking, kl = trainer.epoch_settings(STAGED_LINEAR_KL, epoch, target, *lengths)
                self.assertEqual(ranking, epoch >= 76)
                self.assertAlmostEqual(kl, target * kl_fraction, places=12)
