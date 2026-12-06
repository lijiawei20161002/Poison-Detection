"""Offline numerical diagnostic of derivatives and deletion nonlinearity, not research results."""
import json
import numpy as np

from data_learning_dynamics.mechanisms.contracts import intervention_weights
from data_learning_dynamics.mechanisms.reference import agreement, fit_logistic, losses, pairwise_scores, predicted_change


def check():
    rng = np.random.default_rng(1729)
    x = rng.normal(size=(24, 5))
    y = rng.integers(0, 2, size=len(x))
    qx, qy = rng.normal(size=(9, 5)), rng.integers(0, 2, size=9)
    theta = fit_logistic(x, y)
    scores = pairwise_scores(theta, x, y, qx, qy)
    eps = 1e-4
    finite = []
    for i in range(len(x)):
        plus = fit_logistic(x, y, weights=intervention_weights(len(x), [i], eps))
        minus = fit_logistic(x, y, weights=intervention_weights(len(x), [i], -eps))
        finite.append((losses(plus, qx, qy)-losses(minus, qx, qy)) / (2*eps))
    error = float(np.max(np.abs(scores["exact_hessian"]-np.array(finite))))
    if error > 1e-6:
        raise AssertionError(f"Derivative check failed: {error}")
    observed, predicted = [], []
    for i in range(len(x)):
        w = intervention_weights(len(x), [i], -1.)
        observed.append(losses(fit_logistic(x, y, weights=w), qx, qy)-losses(theta, qx, qy))
        predicted.append(predicted_change(scores["exact_hessian"], w))
    return {"kind": "numerical_check_only", "dtype": "float64", "device": "cpu",
            "max_derivative_absolute_error": error,
            "finite_deletion_diagnostic": agreement(predicted, observed),
            "scientific_claim": None}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
