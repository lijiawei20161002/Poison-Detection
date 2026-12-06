# Influence Computation Scaffold

`analyzer.py` was extracted from the original package. It retains Kronfluence curvature-factor computation, pairwise scores, and save/load interfaces. This component still needs validation and is not a validated new detector. The main package does not import it automatically.

The [new experiment protocol](../../docs/EXPERIMENT_PROTOCOL.md) treats this wrapper as a historical reference pending repair. The new `mechanisms` core does not import it. Modern hybrid-model compatibility and a validated EK-FAC task/adapter remain outstanding.

```bash
python -m pip install -e '.[models,influence]'
```

```python
from data_learning_dynamics.influence.analyzer import InfluenceAnalyzer
```

Callers must supply a `kronfluence.task.Task` that matches the actual model and training objective. The old `ClassificationTask` and `SimpleGenerationTask` remain in the [archive](../../archive/legacy/poison_detection/influence/task.py) and are not exported as default implementations.

## Measurement Assumptions to Check Before Reuse

- Training-side gradients and curvature must correspond to the actual training objective. The query measurement may be a loss, margin, or differentiable behavioral contrast; it need not equal the training loss. The old task comments incorrectly treat any difference between them as invalid.
- Distinguish the mathematical derivative under increased example weight from the library's score sign, normalization, and axis order. The current wrapper returns `[num_train, num_query]`; verify this with known small examples and actual interventions.
- The wrapper retains the old `model.train()` calls, which affect models with dropout. Randomness, batch-loss reduction, and the distinction between sampled and empirical Fisher estimates require auditing. This reorganization does not claim to have resolved these issues.
- Parameter and layer selection, LoRA parameters, damping, and curvature approximation are experimental choices. A diagonal Fisher or EK-FAC approximation is not the exact Hessian.
- Preserve the full pairwise structure initially. `compute_average_influence` and `run_full_analysis` are historical convenience interfaces; an average score does not automatically measure capability or safety.
- Local influence for an individual example, a first-order sum over a group, and full removal followed by retraining are different quantities. Use controlled reweighting and retraining to establish their scope.

This reorganization retains computation interfaces without adding contrastive measurements, cross-fitting, or backdoor decision rules. New task interfaces, estimator validation, and mechanism experiments remain to be implemented.
