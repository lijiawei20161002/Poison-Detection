"""FP64 convex reference for score signs, derivatives and finite interventions.

L(theta,w) = sum_i w_i BCE(x_i theta,y_i)/N + l2 ||theta||^2/2.
Every coordinate (including any supplied intercept) is regularized. Scores have
shape [train, query] and mean d(query loss)/d(w_i) at the fitted optimum.
This reference is not an LLM experiment or evidence for a detector.
"""
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr


def _data(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if (x.ndim != 2 or min(x.shape) == 0 or y.shape != (len(x),)
        or not np.isfinite(x).all() or not np.isin(y, [0., 1.]).all()):
        raise ValueError("Expected finite nonempty X and binary labels")
    return x, y


def losses(theta, x, y):
    x, y = _data(x, y)
    z = x @ theta
    return np.logaddexp(0., z) - y * z


def gradients(theta, x, y):
    x, y = _data(x, y)
    return (expit(x @ theta) - y)[:, None] * x


def _weights(n, weights):
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be finite, nonnegative and have positive mass")
    return w


def fit_logistic(x, y, l2=.1, weights=None, tol=1e-11, max_steps=100):
    """Damped Newton solve; fail instead of returning an unconverged optimum."""
    x, y = _data(x, y)
    if not np.isfinite(l2) or l2 <= 0 or tol <= 0 or max_steps < 1:
        raise ValueError("Positive L2, tolerance and iteration budget required")
    w, theta = _weights(len(x), weights), np.zeros(x.shape[1])
    def objective(t):
        return np.dot(w, losses(t, x, y)) / len(x) + l2 * np.dot(t, t) / 2
    for _ in range(max_steps):
        p = expit(x @ theta)
        g = x.T @ (w * (p - y)) / len(x) + l2 * theta
        if np.linalg.norm(g, ord=np.inf) <= tol:
            return theta
        h = x.T @ ((w * p * (1 - p))[:, None] * x) / len(x) + l2 * np.eye(x.shape[1])
        step = np.linalg.solve(h, g)
        rate, old = 1., objective(theta)
        while objective(theta - rate * step) > old - 1e-4 * rate * np.dot(g, step) + 1e-15:
            rate /= 2
            if rate < 1e-12:
                raise RuntimeError("Newton line search failed")
        theta -= rate * step
    raise RuntimeError("Reference optimization did not converge")


def pairwise_scores(theta, x, y, query_x, query_y, l2=.1, damping=1e-3):
    """Exact Hessian IF, diagonal empirical Fisher and first-order controls.

    grad_cosine is a ranking statistic, not a calibrated derivative.
    diagonal_fisher is an approximation, explicitly distinct from the Hessian.
    """
    x, y = _data(x, y)
    qx, qy = _data(query_x, query_y)
    if l2 <= 0 or damping <= 0 or not np.isfinite([l2, damping]).all():
        raise ValueError("Positive finite L2 and Fisher damping required")
    g, q = gradients(theta, x, y), gradients(theta, qx, qy)
    p = expit(x @ theta)
    h = x.T @ ((p * (1 - p))[:, None] * x) / len(x) + l2 * np.eye(x.shape[1])
    norms = np.linalg.norm(g, axis=1)[:, None] * np.linalg.norm(q, axis=1)[None, :]
    dot = g @ q.T
    return {
        "exact_hessian": -(g @ np.linalg.solve(h, q.T)) / len(x),
        "diagonal_fisher": -((g / (np.mean(g*g, axis=0) + l2 + damping)) @ q.T) / len(x),
        "gradient_dot": -dot / len(x),
        "gradient_cosine": -np.divide(dot, norms, out=np.zeros_like(dot), where=norms > 0),
    }


def predicted_change(scores, weights):
    scores = np.asarray(scores, dtype=np.float64)
    weights = _weights(scores.shape[0], weights)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite [train, query] scores")
    return (weights - 1) @ scores


def agreement(predicted, observed, zero_tolerance=1e-9):
    """Report undefined rank/sign cases, not manufactured zero correlations."""
    p, o = np.asarray(predicted), np.asarray(observed)
    if p.shape != o.shape or p.size == 0 or not np.isfinite(p).all() or not np.isfinite(o).all():
        raise ValueError("Paired finite nonempty predictions required")
    p, o = p.ravel(), o.ravel()
    nonzero = np.abs(o) > zero_tolerance
    rho = None if p.size < 2 or np.ptp(p) == 0 or np.ptp(o) == 0 else float(spearmanr(p, o).statistic)
    return {"n": p.size, "spearman": rho,
            "rmse": float(np.sqrt(np.mean((p-o)**2))),
            "sign_agreement": float(np.mean(np.sign(p[nonzero]) == np.sign(o[nonzero]))) if nonzero.any() else None,
            "nonzero_effects": int(nonzero.sum()), "zero_tolerance": zero_tolerance}
