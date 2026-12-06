"""Independent numerical checks of the proposed intervention definitions."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_learning_dynamics.mechanisms.contracts import (
    Example, intervention_weights, load_json, validate_examples, validate_plan,
)
from data_learning_dynamics.mechanisms.reference import (
    agreement, fit_logistic, losses, pairwise_scores, predicted_change,
)
from experiments.mechanisms.plan import summarize


class ContractTests(unittest.TestCase):
    def test_independent_roles_and_intentional_probes(self):
        train = Example("a", "train", "question a", "yes", "entity-a")
        probe = Example("s", "self_probe", "question a", "yes", "entity-a", "a")
        heldout = Example("b", "test", "question b", "no", "entity-b")
        self.assertEqual(len(validate_examples([train, probe, heldout])), 64)
        self.assertEqual(set(train.model_input()), {"prompt", "response"})
        for bad in (replace(heldout, independence_id="entity-a"),
                    replace(heldout, prompt=" QUESTION   A "),
                    replace(probe, reference_train_id="missing"),
                    replace(probe, response="changed")):
            with self.assertRaises(ValueError):
                validate_examples([train, bad])

    def test_normalization_changes_all_retained_weights(self):
        fixed = intervention_weights(4, [0], -1.)
        normalized = intervention_weights(4, [0], -1., "retained_mean")
        np.testing.assert_array_equal(fixed, [0, 1, 1, 1])
        np.testing.assert_allclose(normalized, [0, 4/3, 4/3, 4/3])
        scores = np.arange(8).reshape(4, 2)
        np.testing.assert_allclose(predicted_change(scores, normalized), (normalized-1) @ scores)
        self.assertFalse(np.allclose(predicted_change(scores, normalized), -scores[0]))

    def test_invalid_interventions_fail(self):
        for indices, delta in (([1, 1], -1), ([8], -1), ([True], -1), ([0], -2), ([0], float("nan")), ([0, 1], -1)):
            with self.assertRaises(ValueError):
                intervention_weights(2, indices, delta)

    def test_plan_does_not_authorize_execution(self):
        path = Path(__file__).resolve().parents[1] / "configs/mechanisms/review_v1.json"
        plan = load_json(path)
        report = summarize(plan)
        self.assertFalse(report["research_execution_enabled"])
        self.assertIn("ekfac", report["pending_baselines"])
        plan["status"] = "approved"
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text('{"status":"review_only","status":"approved"}')
            with self.assertRaises(ValueError):
                load_json(path)


class InfluenceReferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.x, self.y = rng.normal(size=(16, 4)), rng.integers(0, 2, size=16)
        self.qx, self.qy = rng.normal(size=(7, 4)), rng.integers(0, 2, size=7)
        self.theta = fit_logistic(self.x, self.y)

    def test_exact_derivative_sign_scale_axes_against_reoptimization(self):
        scores = pairwise_scores(self.theta, self.x, self.y, self.qx, self.qy)["exact_hessian"]
        self.assertEqual(scores.shape, (16, 7))
        eps = 1e-4
        for i in (0, 3, 12):
            plus = fit_logistic(self.x, self.y, weights=intervention_weights(16, [i], eps))
            minus = fit_logistic(self.x, self.y, weights=intervention_weights(16, [i], -eps))
            finite = (losses(plus, self.qx, self.qy)-losses(minus, self.qx, self.qy)) / (2*eps)
            np.testing.assert_allclose(scores[i], finite, rtol=1e-5, atol=1e-8)

    def test_self_upweight_reduces_self_loss(self):
        scores = pairwise_scores(self.theta, self.x, self.y, self.x, self.y)["exact_hessian"]
        self.assertTrue((np.diag(scores) <= 1e-12).all())

    def test_group_finite_removal_not_declared_exact(self):
        base = losses(self.theta, self.qx, self.qy)
        def effect(indices):
            t = fit_logistic(self.x, self.y, weights=intervention_weights(16, indices, -1.))
            return losses(t, self.qx, self.qy)-base
        interaction = effect([0, 1])-effect([0])-effect([1])
        self.assertGreater(np.linalg.norm(interaction), 1e-6)

    def test_dataset_replication_halves_weight_derivative(self):
        original = pairwise_scores(self.theta, self.x, self.y, self.qx, self.qy)["exact_hessian"]
        x, y = np.tile(self.x, (2, 1)), np.tile(self.y, 2)
        doubled = pairwise_scores(fit_logistic(x, y), x, y, self.qx, self.qy)["exact_hessian"]
        np.testing.assert_allclose(doubled[:16], original/2, atol=1e-10)

    def test_undefined_correlations_are_null(self):
        result = agreement([0, 0], [0, 0])
        self.assertIsNone(result["spearman"])
        self.assertIsNone(result["sign_agreement"])


if __name__ == "__main__":
    unittest.main()
