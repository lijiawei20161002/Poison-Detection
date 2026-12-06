"""Print a review inventory without importing model libraries or using a GPU."""
import argparse
import json
from pathlib import Path

from data_learning_dynamics.mechanisms.contracts import canonical_hash, load_json, validate_plan


def summarize(plan):
    validate_plan(plan)
    pending = [m["id"] for m in plan["methods"] if m["status"] in {"integration_pending", "conditional"}]
    return {
        "status": "review_only", "research_execution_enabled": False,
        "plan_sha256": canonical_hash(plan), "questions": plan["questions"],
        "models": [{k: m[k] for k in ("id", "role", "revision", "validation")} for m in plan["models"]],
        "pending_baselines": pending,
        "review_rounds": plan["review_rounds"],
        "next_step": "Review estimands, data controls, model/estimator compatibility, then freeze exact runs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mechanisms/review_v1.json"))
    args = parser.parse_args()
    print(json.dumps(summarize(load_json(args.config)), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
