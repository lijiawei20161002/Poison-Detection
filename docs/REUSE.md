# Reuse Audit and Migration Record

This reorganization follows the four research questions in the root README. The source commit is `1ae00fd0941056c9a7b1d3a8185bc96b8fbc7ff0`. All 109 files from the original working tree are preserved in `archive/legacy/`, with individual SHA-256 hashes in the [manifest](../archive/manifest.json). Git history has not been rewritten.

Reusable components were extracted into the active tree, while the archive retains their original versions. Active runtime code does not depend on archived modules. References to validation below describe existing numerical or regression checks; they do not establish the new research hypotheses.

## Project and Package Name

The active project is **Data & Learning Dynamics**, with repository directory `data-learning-dynamics`, distribution name `data-learning-dynamics`, and Python package `data_learning_dynamics`. Active imports, package discovery, documentation links, and runner code hashes use the new package path. Existing editable installations should be reinstalled from the renamed directory.

The previous project name, `Poison-Detection`, and package name, `poison_detection`, remain in the preserved historical tree, source-path columns below, and original copyright attribution. The archive manifest continues to describe the original files.

## Components Retained in the Active Tree

| Original source | Current entry point | Decision and limits |
| --- | --- | --- |
| `coling2027/core.py` | `data_learning_dynamics/scoring.py` | Retains PD, NLL, token statistics, AUROC/AUPRC, budget metrics, tie handling, and calibration. Scoring formulas are unchanged. The unavailable released Z-Score adapter was removed. Binary-classification assumptions and comparators that assume a known target remain explicit. |
| `coling2027/data.py` | `data_learning_dynamics/data.py` | Retains pinned revisions, stable IDs, balanced sampling, deduplication, role separation, and CF / SCPN construction. Adds an explicit HiddenKiller checkout path and argument checks; sampling rules for valid settings are unchanged. This is not a general interface for clean-label attacks or generative data. |
| `rebuttal/causal_utils.py` | `data_learning_dynamics/causal.py` | Preserves absolute last-token indexing, position IDs, and response-only label masking without changes. Existing padding regression checks apply; historical GSM8K effectiveness claims do not carry over. |
| `poison_detection/influence/analyzer.py` | `data_learning_dynamics/influence/analyzer.py` | Retains the optional Kronfluence factor and pairwise computation scaffold. Only the package path, documentation, the task type annotation, and logging imports changed. The computation has not been repaired or revalidated; task definitions, model randomness, gradient scaling, curvature approximations, and score signs need validation. |
| `coling2027/run.py` | `experiments/sentiment/run.py` | Retains training, scoring, fixed-budget removal, and retraining from the base model. Updates imports, code hashes, and output locations; supports an explicit external data path; omits the unavailable baseline; removes the hard-coded `/workspace` cache path. Still a CUDA-based binary FLAN-T5 baseline. |
| `coling2027/test_core.py` | `tests/test_scoring.py` | Retains formula, label-permutation, tie, and threshold checks with updated imports. |
| `rebuttal/test_causal_utils.py` | `tests/test_causal.py` | Retains padding and randomly initialized small-Transformer regression checks with updated imports. |
| `scripts/smoke_scores.py` | Same path | Retains the scoring check that requires no model or download, with updated imports. |
| `docs/data_statistics.csv` and three `docs/aggregate_results/*.csv` files | Same paths | Aggregate data are unchanged and can be compared byte-for-byte with the archive. They cannot reconstruct per-example records. |

The base installation depends only on NumPy, SciPy, and scikit-learn. Model, test, and influence dependencies are separated into extras in `pyproject.toml`. These declarations are not a new GPU reproduction lockfile. Historical environment lockfiles remain in the archive.

## Archived References That May Be Useful

| Archived path, relative to `archive/legacy/` | Potential reuse | Reason for keeping it outside the active workflow |
| --- | --- | --- |
| `poison_detection/influence/task.py` | Kronfluence task interface structure | The old classification task uses causal concatenation and lacks general padding and attention handling. Replacement of non-finite losses, clamping, and training-loss / measurement definitions require a fresh audit. It should not be copied directly as a new task implementation. |
| `rebuttal/ife.py` | Per-example gradients, diagonal Fisher, and projection computations | Coupled to old data structures, transformations, and review experiment scripts. The high/low-variance detection rules should not be inherited with these computations. |
| `coling2027/removal_controls.py` | Paired removal controls, checkpoint replay, and recording conventions | Depends on original run files, private model artifacts, and old paths absent from this checkout. The active baseline can run new removal-and-retraining experiments but cannot replace those historical records. |
| `coling2027/deep_audit.py`, `rebuttal/audit_gsm8k_padding.py` | Audit approaches, implementation failures, and budget diagnostics | Specific to old protocols. New research needs its own per-example records and explicit intervention definitions. |
| `poison_detection/data/loader.py`, `dataset.py`, `poisoner.py` | Historical instruction formats and attack construction | Assumes old local corpora or training interfaces. Prefer the traceable active data recipe. |

## Other Archived Material

- `poison_detection/detection/`, `pipeline.py`, and `evaluation/`: old detectors, transformation fusion, and detection pipelines. No default automatic-removal method is retained before the research assumptions are established.
- `poison_detection/data/transforms/`: lexical substitutions, negation, fixed style wrappers, and related transformations. Some change semantics and are not validated counterfactual generators for the new research.
- `poison_detection/utils/`: old model loading and numerical monkey patches. The active package does not load these patches automatically.
- `experiments/` and `rebuttal/`: historical model and attack experiments, review scripts, and reports.
- `coling2027/`: the complete old protocol, batch experiments, plotting, summaries, and paper exports. Reusable components have been extracted separately.
- Release audits, checklists, and artifact statements in `docs/`, plus `output/pdf/`: historical submission and release materials.
- Release builders and repository verifiers in `scripts/`, `release_files.txt`, and old requirements and setup files: historical release tools. They do not certify the reorganized root and cannot be used from the archive as verifiers for the current Git root.

## Work Still Required

Q1-Q3 need new example and query roles, semantic and surface-form controls, and individual and group intervention records. Q4 needs estimates paired with actual reweighting, continued training, and removal followed by retraining. The current checkout has no implementation of cross-fitting, contrastive influence, or group-interaction estimation, and no result establishing a valid separation of the three learning effects.

Each new run should record at least the data source and revision, split and example IDs, training seed and code hashes, training objective, query measurement, parameter scope, curvature approximation and damping, intervention size, update budget, and corresponding predictions. Poison ground truth belongs in final evaluation or explicitly labeled oracle experiments, not candidate selection under an unknown attack.

Validate minimal mechanisms before scaling up. Archived failures and negative results remain constraints on experimental design; they should not be removed or recast as evidence for a new method.

## Validation Performed During Reorganization

Editable installation, the model-free scoring check, and the classification runner's `--help` check passed in a temporary CPU environment. All 16 unit tests passed, covering scoring, label permutation, ties, thresholds, padding and response masking, and agreement between the offline data recipe and its archived version. The check environment used Python 3.13, PyTorch 2.11.0, and Transformers 4.57.6. This does not reproduce the historical GPU environment.

SHA-256 hashes for all 109 archived files match the records made before reorganization. The four retained CSVs are byte-for-byte identical to the archive. Local links in active documentation and Python syntax checks passed. No research data or model weights were downloaded, no GPU training was rerun, and neither Kronfluence computations nor the new research hypotheses were validated.
