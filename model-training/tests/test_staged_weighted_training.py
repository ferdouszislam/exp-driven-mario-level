"""Verify the epoch schedule and ranker handoff for staged weighted models."""

from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_weighted_pipelines import TRAINING_ROOT, pipeline

sys.path.insert(0, str(TRAINING_ROOT))

from staged_training import STAGED_FIXED_KL, STAGED_LINEAR_KL, epoch_settings, phase_lengths


PIPELINES = (
    ("initial_model_architecture_softmax_weighted_staged_fixed_kl", STAGED_FIXED_KL),
    ("initial_model_architecture_softmax_weighted_staged_linear_kl", STAGED_LINEAR_KL),
    ("model_arch_2_architecture_softmax_weighted_staged_fixed_kl", STAGED_FIXED_KL),
    ("model_arch_2_architecture_softmax_weighted_staged_linear_kl", STAGED_LINEAR_KL),
)


class StagedWeightedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_local_trainers_default_to_150_epochs_and_require_both_phases(self):
        for name, _ in PIPELINES:
            with self.subTest(pipeline=name), pipeline(name) as (model, trainer):
                args = trainer.parse_args([])
                self.assertEqual(args.epochs, 150)
                self.assertEqual(args.hyperparameters_file.parent, TRAINING_ROOT / name)
                self.assertTrue(args.hyperparameters_file.is_file())
                self.assertIs(trainer.PairwiseCNNVAE, model.PairwiseCNNVAE)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    trainer.parse_args(["--epochs", "1"])

    def test_schedule_boundaries_for_default_odd_and_short_budgets(self):
        target_kl = 1e-3  # The configured row supplies the target.
        for total, pretrain, warmup in ((150, 75, 25), (23, 11, 4), (5, 2, 1), (2, 1, 1)):
            with self.subTest(total_epochs=total):
                self.assertEqual(phase_lengths(STAGED_LINEAR_KL, total), (pretrain, warmup))
                self.assertEqual(phase_lengths(STAGED_FIXED_KL, total), (pretrain, 0))
                for epoch in range(1, total + 1):
                    joint = epoch > pretrain
                    self.assertEqual(epoch_settings(STAGED_FIXED_KL, epoch, target_kl, pretrain, 0),
                                     (joint, target_kl))
                    ramp_kl = target_kl * min(1, (epoch - 1) / max(1, warmup - 1))
                    self.assertEqual(epoch_settings(STAGED_LINEAR_KL, epoch, target_kl, pretrain, warmup),
                                     (joint, ramp_kl))

    def test_transition_trains_ranker_and_keeps_training_the_vae(self):
        x_a = torch.zeros(1, 22, 16, 176)
        x_a[:, 2] = 1
        x_a[:, 21, 9, 10:20] = 1
        x_b = x_a.clone()
        x_b[:, 2, 8, 10:20] = 0
        x_b[:, 6, 8, 10:20] = 1
        batch = (x_a, x_b, torch.ones(1))
        entry = {
            "instance_id": "pair", "split": "train_set",
            "preferred_level_id": "first", "less_preferred_level_id": "second",
            "playthroughs": [
                {"level_id": name, "files": {"encoding": name}} for name in ("first", "second")
            ],
        }
        data = SimpleNamespace(entries=[entry], validation_entries=[], tensors={"first": x_a[0], "second": x_b[0]})
        device = torch.device("cpu")

        for name, mode in PIPELINES:
            with self.subTest(pipeline=name), pipeline(name) as (model_module, trainer):
                torch.manual_seed(42)
                model = model_module.PairwiseCNNVAE()
                hp = trainer.Hyperparameters(1e-4, 0.1, 1e-4, 0.1, 3)
                optimizer = torch.optim.Adam(model.parameters(), lr=hp.learning_rate)
                rank_parameters = tuple(model.fc_tail.parameters())
                pretrain_epochs, warmup_epochs = phase_lengths(mode, 2)
                with patch.object(model.fc_tail, "forward", wraps=model.fc_tail.forward) as rank_forward:
                    for epoch in (1, 2):
                        rank, effective_kl = epoch_settings(mode, epoch, hp.lambda_kl, pretrain_epochs, warmup_epochs)
                        epoch_hp = replace(hp, lambda_kl=effective_kl)
                        encoder = model.mu_head.weight.detach().clone()
                        decoder = model.decoder_convs[-1].weight.detach().clone()
                        rank_weights = [parameter.detach().clone() for parameter in rank_parameters]

                        optimization = trainer.train_one_epoch(
                            model, [batch], optimizer, epoch_hp, device, train_ranking=rank,
                        )
                        metrics, predictions = trainer.evaluate_training_pairs(
                            model, data, [entry], epoch_hp, 1, device, 43, train_ranking=rank,
                        )

                        self.assertFalse(torch.equal(model.mu_head.weight, encoder))
                        self.assertFalse(torch.equal(model.decoder_convs[-1].weight, decoder))
                        for values in (optimization, metrics):
                            expected = hp.lambda_rec * values["reconstruction_loss"]
                            expected += effective_kl * values["kl_divergence"]
                            if rank:
                                expected += hp.lambda_rank * values["ranking_bce"]
                            else:
                                self.assertIsNone(values.get("ranking_bce"))
                            self.assertAlmostEqual(values["total_loss"], expected, places=6)

                        if rank:
                            self.assertEqual(rank_forward.call_count, 3)
                            self.assertEqual(len(predictions), 2)
                            self.assertIn("accuracy", metrics)
                            self.assertTrue(any(not torch.equal(param, before) for param, before in
                                                zip(rank_parameters, rank_weights, strict=True)))
                            self.assertTrue(all(param in optimizer.state for param in rank_parameters))
                        else:
                            rank_forward.assert_not_called()
                            self.assertFalse(predictions)
                            self.assertIsNone(metrics.get("accuracy"))
                            self.assertTrue(all(param.grad is None for param in rank_parameters))
                            self.assertTrue(all(param not in optimizer.state for param in rank_parameters))
                            for parameter, before in zip(rank_parameters, rank_weights, strict=True):
                                self.assertTrue(torch.equal(parameter, before))
