"""Explicit data roles, intervention normalization, and review-plan validation."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


INDEPENDENT_ROLES = {"development", "anchor", "calibration", "test"}
PROBE_ROLES = {"self_probe", "near_duplicate_probe"}
ROLES = {"train"} | INDEPENDENT_ROLES | PROBE_ROLES


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def load_json(path):
    """Reject duplicate keys and nonfinite values instead of silently accepting them."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def bad_constant(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=bad_constant)


@dataclass(frozen=True)
class Example:
    id: str
    role: str
    prompt: str
    response: str
    independence_id: str
    reference_train_id: str | None = None

    def model_input(self):
        """Only observed prompt/response enter the objective, never evaluation truth."""
        return {"prompt": self.prompt, "response": self.response}


def validate_examples(examples):
    """Reject ID, prompt, or independence-group leakage across independent roles.

    Intentional self/near-duplicate probes must point to their training example.
    Independence IDs must be assigned using source/entity/template-family audits;
    this structural check is not a semantic deduplicator.
    """
    if not examples:
        raise ValueError("Empty dataset")
    by_id, groups, prompts = {}, {}, {}
    for row in examples:
        if row.role not in ROLES or not all(isinstance(x, str) and x.strip()
            for x in (row.id, row.prompt, row.response, row.independence_id)):
            raise ValueError(f"Invalid example: {row.id}")
        if row.id in by_id:
            raise ValueError(f"Duplicate example ID: {row.id}")
        by_id[row.id] = row
        if row.role not in PROBE_ROLES:
            if row.reference_train_id is not None:
                raise ValueError("Only dependent probes may reference training examples")
            for key, mapping in ((row.independence_id, groups),
                                 (" ".join(row.prompt.casefold().split()), prompts)):
                previous = mapping.setdefault(key, row.role)
                if previous != row.role:
                    raise ValueError(f"Leakage between {previous} and {row.role}: {row.id}")
    for row in examples:
        if row.role in PROBE_ROLES:
            source = by_id.get(row.reference_train_id)
            if source is None or source.role != "train":
                raise ValueError(f"Probe requires a training reference: {row.id}")
            if source.independence_id != row.independence_id:
                raise ValueError(f"Probe independence group mismatch: {row.id}")
            if row.role == "self_probe" and row.model_input() != source.model_input():
                raise ValueError(f"Self probe differs from its training example: {row.id}")
    return canonical_hash([asdict(row) for row in examples])


def intervention_weights(n, indices, delta, normalization="fixed_mass"):
    """Weights for L = sum_i w_i loss_i / N, N fixed to the original pool.

    delta=-1 means deletion. retained_mean instead rescales the remaining
    weights to total N. These are different interventions, including under L2.
    """
    if type(n) is not int or n < 1 or not math.isfinite(delta) or delta < -1:
        raise ValueError("Require N > 0 and finite delta >= -1")
    indices = tuple(indices)
    if (not indices or len(set(indices)) != len(indices)
        or any(type(i) is not int or i < 0 or i >= n for i in indices)):
        raise ValueError("Intervention indices must be unique and in range")
    weights = np.ones(n, dtype=np.float64)
    weights[list(indices)] += delta
    if weights.sum() <= 0:
        raise ValueError("Cannot remove all training mass")
    if normalization == "retained_mean":
        weights *= n / weights.sum()
    elif normalization != "fixed_mass":
        raise ValueError(f"Unknown normalization: {normalization}")
    return weights


def validate_plan(plan):
    """Validate a review plan; this is intentionally not a launch authorization."""
    required = {"schema_version", "status", "source_review_date", "questions",
                "models", "methods", "design", "review_rounds"}
    if set(plan) != required or plan["schema_version"] != 1:
        raise ValueError("Unknown or missing plan fields/schema")
    if plan["status"] != "review_only":
        raise ValueError("This planner supports review_only, not machine execution")
    if plan["questions"] != ["Q1", "Q2", "Q3", "Q4"]:
        raise ValueError("Keep the README Q1–Q4 mapping")
    for collection in ("models", "methods"):
        ids = [item["id"] for item in plan[collection]]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Empty or duplicate {collection}")
    for model in plan["models"]:
        if model["revision"] is not None and not re.fullmatch(r"[0-9a-f]{40}", model["revision"]):
            raise ValueError(f"Unpinned model revision: {model['id']}")
        if model["validation"] not in {"pending", "offline_reference"}:
            raise ValueError("No pretrained-model validation has been recorded")
    valid_methods = {"reference_implemented", "core_implemented", "integration_pending",
                     "conditional", "historical_control"}
    if any(method["status"] not in valid_methods for method in plan["methods"]):
        raise ValueError("Unknown baseline status")
    design = plan["design"]
    if design["primary_normalization"] != "fixed_mass":
        raise ValueError("Reference derivatives use fixed original N")
    if design["secondary_normalization"] != "retained_mean":
        raise ValueError("Declare retained-mean deletion separately")
    if design["score_convention"] != "d_query_loss_d_example_weight":
        raise ValueError("Score sign/units must be explicit")
    seeds = design["confirmatory_seeds"]
    if len(seeds) < 5 or len(set(seeds)) != len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError("Review proposal requires at least five distinct paired seeds")
    if set(design["pilot_seeds"]) & set(seeds):
        raise ValueError("Pilot and confirmatory seeds must differ")
    if any(not math.isfinite(x) or not 0 < x < 1 for x in design["local_epsilons"]):
        raise ValueError("Invalid local perturbation size")
    if len(plan["review_rounds"]) < 2 or any(r["status"] != "pending" for r in plan["review_rounds"]):
        raise ValueError("Review completion cannot be inferred by this planner")
    return plan
