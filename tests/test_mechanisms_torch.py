"""CPU checks with freshly initialized weights; no downloads or CUDA required."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from data_learning_dynamics.mechanisms.torch_core import (
    TrainingSettings, collate, encode_response, gradient_controls, make_schedule,
    per_example_gradients, per_example_nll, sgd_weight_jacobian, train_replay,
)


class Tokenizer:
    eos_token_id = 1
    bos_token_id = 2

    def __call__(self, text, **kwargs):
        return {"input_ids": [3 + ord(c) % 20 for c in text],
                "offset_mapping": [(i, i+1) for i in range(len(text))]}


class TinyLM(nn.Module):
    """Small next-token fixture with dropout for RNG replay checks."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(24, 5)
        self.dropout = nn.Dropout(.2)
        self.output = nn.Linear(5, 24)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.output(self.dropout(self.embedding(input_ids))))


class TorchCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(71)
        self.model = TinyLM().double()
        self.rows = [encode_response(Tokenizer(), "ab", response, 30) for response in ("c", "def", "gh")]

    def test_mask_eos_and_no_silent_truncation(self):
        labels = self.rows[0]["labels"].tolist()
        self.assertEqual(labels[:3], [-100]*3)
        self.assertEqual(labels[-1], Tokenizer.eos_token_id)
        with self.assertRaises(ValueError):
            encode_response(Tokenizer(), "ab", "long", 4)
        class Crossing(Tokenizer):
            def __call__(self, text, **kwargs):
                return {"input_ids": [3], "offset_mapping": [(0, len(text))]}
        with self.assertRaises(ValueError):
            encode_response(Crossing(), "ab", "c", 30)

    def test_loss_padding_batch_and_causal_shift(self):
        self.model.eval()
        batch = collate(self.rows, 0)
        combined = per_example_nll(self.model, batch)
        single = torch.cat([per_example_nll(self.model, collate([row], 0)) for row in self.rows])
        torch.testing.assert_close(combined, single)
        logits = self.model(**batch).logits[0]
        targets = self.rows[0]["labels"]
        positions = [i for i in range(1, len(targets)) if targets[i] != -100]
        manual = torch.stack([F.cross_entropy(logits[i-1:i], targets[i:i+1]) for i in positions]).mean()
        torch.testing.assert_close(combined[0], manual)
        batch["labels"][0, -1] = 1
        with self.assertRaises(ValueError):
            per_example_nll(self.model, batch)

    def test_gradient_is_single_example_not_batch_scaled(self):
        names = [name for name, _ in self.model.named_parameters()]
        self.model.train()
        g = per_example_gradients(self.model, self.rows, 0, names)
        self.assertTrue(self.model.training)
        g2 = per_example_gradients(self.model, self.rows[:1], 0, names)
        torch.testing.assert_close(g[0], g2[0])
        with self.assertRaises(MemoryError):
            per_example_gradients(self.model, self.rows, 0, names, max_bytes=1)
        controls = gradient_controls(g, g)
        self.assertTrue((controls["gradient_dot"].diag() <= 0).all())

    def test_real_transformer_loss_matches_model_objective(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        model = GPT2LMHeadModel(GPT2Config(vocab_size=24, n_positions=32,
            n_embd=8, n_layer=1, n_head=2)).double().eval()
        batch = collate(self.rows, 0)
        combined = per_example_nll(model, batch)
        individually = []
        for row in self.rows:
            single = collate([row], 0)
            individually.append(model(**single).loss)
        # A single-example token mean equals our equal-example objective.
        # Model loss on a mixed-length batch would instead average all tokens.
        torch.testing.assert_close(combined, torch.stack(individually).to(combined.dtype), atol=1e-6, rtol=1e-6)

    def test_adam_checkpoint_replay_preserves_dropout_and_optimizer(self):
        schedule = make_schedule(3, 8, 2, 99)
        settings = TrainingSettings(learning_rate=.01, optimizer="adamw", weight_decay=.02)
        first, resumed, repeated = deepcopy(self.model), deepcopy(self.model), deepcopy(self.model)
        result = train_replay(first, self.rows, schedule, np.ones(3), settings, checkpoint_steps=[0, 3])
        replay = train_replay(resumed, self.rows, schedule, np.ones(3), settings, resume=result["checkpoints"][3])
        train_replay(repeated, self.rows, schedule, np.ones(3), settings)
        for a, b, c in zip(first.parameters(), resumed.parameters(), repeated.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            torch.testing.assert_close(a, c, atol=0, rtol=0)
        self.assertEqual(result["history"][3:], replay["history"])
        changed = schedule[:-1]
        with self.assertRaises(ValueError):
            train_replay(resumed, self.rows, changed, np.ones(3), settings, resume=result["checkpoints"][3])

    def test_zero_weight_does_not_renormalize_or_resample(self):
        schedule = [[0, 1]]
        settings = TrainingSettings(learning_rate=.01, optimizer="sgd")
        actual, manual = deepcopy(self.model), deepcopy(self.model)
        result = train_replay(actual, self.rows, schedule, [0, 1, 1], settings)
        torch.manual_seed(settings.seed)
        manual.train()
        loss = per_example_nll(manual, collate(self.rows[:2], 0))[1] / 2
        loss.backward()
        with torch.no_grad():
            for p in manual.parameters():
                p -= settings.learning_rate*p.grad
        for a, b in zip(actual.parameters(), manual.parameters()):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        self.assertEqual(result["history"][0]["sampled_weight_mass"], 1.)

    def test_unrolled_derivative_matches_finite_training_program(self):
        x = torch.tensor([[1., 2.], [-1., .5], [.3, -.4]], dtype=torch.float64)
        y = torch.tensor([1., 0., 1.], dtype=torch.float64)
        schedule, lr = [[0, 1], [1, 2], [0, 2]], .1
        def train_loss(t):
            return F.binary_cross_entropy_with_logits(x @ t, y, reduction="none")
        def query(t):
            return train_loss(t)[:2]
        initial = torch.zeros(2, dtype=torch.float64)
        predicted = sgd_weight_jacobian(initial, train_loss, query, schedule, 3, lr)
        def run(w):
            t = initial.clone().requires_grad_(True)
            for indices in schedule:
                loss = (train_loss(t)[indices] * w[indices]).mean()
                t = (t-lr*torch.autograd.grad(loss, t)[0]).detach().requires_grad_(True)
            return query(t).detach()
        for i in range(3):
            plus, minus = torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
            plus[i] += 1e-5
            minus[i] -= 1e-5
            torch.testing.assert_close(predicted[i], (run(plus)-run(minus))/2e-5, atol=1e-8, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
