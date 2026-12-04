# Data & Learning Dynamics

*How training examples shape memorization, generalization, and behavioral dependencies.*

This repository studies the relationship between training data and model behavior: what an example contributes, where its influence transfers, how examples act together, and whether these dependencies can be measured and changed reliably. Backdoors provide one controlled setting for studying these questions.

We are interested in individual memorization, capability learning, and backdoor dependence. These need not be mutually exclusive categories of examples. Memorizing long-tail knowledge can help generalization, and one example can contribute to both normal capabilities and backdoor associations. We do not assume a three-way classifier or equate an influence score with maliciousness.

## Four Fundamental Questions

Across these questions, we aim to measure how example-level and group-level effects evolve over training stages. Checkpoint comparisons, influence estimates, and matched interventions provide complementary measurements of that evolution.

### Q1. How much of a training example's effect is specific to that example?

Compare models trained with and without an example, measuring changes on the example itself, near duplicates, and independent test examples. Distinguish dependence on an individual example from transferable contributions, with legitimate long-tail examples as controls.

- **Measurements:** changes in predictions on the example itself, effects on near duplicates, and effects on unseen examples.
- **Controls:** ordinary examples, legitimate rare examples, independently mislabeled examples, and duplicates.
- **Open question:** can self-influence approximate this dependence? High self-influence alone does not establish memorization or poisoning.

### Q2. Along which factors does training influence transfer?

Vary task semantics and surface form separately to examine whether an example's contribution follows task capabilities, answer formats, vocabulary, or a trigger condition. Backdoors can also generalize, so generalization alone does not identify what the model has learned.

- **Measurements:** differences in influence across queries with the same meaning but different wording, and queries with different meanings but shared surface features.
- **Controls:** labels, base-model NLL, length, output format, domain, and paraphrase quality.
- **Open question:** can attribution of behavioral differences explain ordinary error correction, fitting mislabeled examples, and shared shortcuts? A paraphrase is not automatically a valid counterfactual.

### Q3. How do examples reinforce, substitute for, or depend on one another?

Compare reweighting, removal, and retraining for individual examples and groups. A small individual effect may reflect redundant support from other examples. Strong influence within a group may also arise from a legitimate semantic subgroup.

- **Measurements:** individual effects, group effects, and departures from the sum of individual effects.
- **Controls:** clean groups matched for size, labels, and difficulty, plus groups with different levels of duplication.
- **Open question:** does jointly supported behavior depend on semantics or shortcuts? Dense clusters in an influence graph should not be labeled as poisoned without further evidence.

### Q4. What actual changes can an influence estimate predict?

Distinguish small reweighting, local continued optimization, and removal followed by retraining from the same base model. Compare classical influence functions, curvature approximations, training-trajectory attribution, and direct interventions without committing to CLUES or any single estimator.

- **Measurements:** agreement between predicted and observed changes in direction, ranking, magnitude, and stability across seeds.
- **Controls:** random interventions, matched removal counts and update budgets, clean utility, and performance across example groups.
- **Open question:** when is a local approximation sufficient, and when does it fail? Backdoor attack success rate (ASR) and clean utility test downstream usefulness; attribution validity also requires direct evaluation.

## Research Status

These questions remain to be tested. The new protocol is not implemented, and no new experimental results establish that the three learning effects have been separated.

The active tree retains basic scoring, data construction, response-only encoding, a historical baseline runner using a common comparison protocol, and an influence computation scaffold that needs validation. Previous methods, paper experiments, and original reports are archived in full. Aggregate measurements are unchanged. See the [reuse inventory](docs/REUSE.md) for component decisions and the [data inventory](docs/DATA.md) for actual availability.

## Layout and Reusable Components

```text
data_learning_dynamics/
  scoring.py             PD / NLL baselines, detection metrics, tie handling, thresholds
  data.py                IMDB / SST-2 construction with pinned source revisions
  causal.py              Padding-safe readout and response-only label masking
  influence/analyzer.py  Optional Kronfluence scaffold; requires validation
experiments/sentiment/   Historical classification baseline; separate output directory
tests/                  Numerical, encoding, and data-construction regression checks
docs/                   Reuse notes, data inventory, unchanged aggregate CSVs
scripts/                Model-free scoring and archive-integrity checks
archive/legacy/         Complete previous working tree with its internal layout intact
archive/manifest.json   Source commit and SHA-256 hashes for all 109 original files
```

## Quick Checks

The repository directory is `data-learning-dynamics`, and the Python package is `data_learning_dynamics`. Run these commands from the repository root. The base installation does not load models or require Kronfluence:

```bash
python -m pip install -e .
python scripts/smoke_scores.py
python scripts/check_archive.py
```

Numerical and encoding regression tests use PyTorch and Transformers. Small models in the tests are randomly initialized; no weights or datasets are downloaded:

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests -v
```

The retained classification runner provides PD / NLL and removal-and-retraining controls. **It does not implement the new research protocol above.**

```bash
python -m pip install -e '.[models]'
python -m experiments.sentiment.run \
  --dataset imdb --attack cf --n 1000 --rate 0.05 --seed 42 \
  --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab \
  --remove PD_observed,base_label_NLL,random,oracle --budget 0.05
```

This runner requires a CUDA GPU and fetches the model and IMDB as needed. Results, examples, and weights are written to `outputs/sentiment/` by default. New runs do not overwrite the archive. The unavailable released Z-Score implementation is explicitly omitted, so this does not reproduce every historical comparison. See the [baseline notes](experiments/sentiment/README.md) for SST-2 input paths and dependency limits.

See the [influence scaffold notes](data_learning_dynamics/influence/README.md) for its scope and unresolved issues. Initial mechanism experiments should establish agreement between estimates and interventions before expanding model and attack scale.

## Data and Historical Evidence

This checkout contains four aggregate CSVs. It does not contain raw training text, rewritten text, per-example logits, influence matrices, checkpoints, or private research backups. Aggregate results can support checks of past conclusions and the design of controls, but cannot support new per-example attribution computations.

- [Historical main experiments and removal results](archive/legacy/coling2027/RESULTS.md)
- [Base NLL and confidence-based removal controls](archive/legacy/coling2027/removal_controls/RESULTS.md)
- [Margin, budget, and GSM8K implementation audits](archive/legacy/coling2027/deep_audit/FINDINGS.md)
- [Earlier IFE / PD reproduction attempts and failure records](archive/legacy/rebuttal/FINDINGS.md)

These reports use different protocols. Historical IFE results, large-model results with a known attack target, and generative experiments with implementation issues do not establish the new research hypotheses.

## Methodological Background

The research questions guide the choice of estimator. These works offer complementary starting points and help define what a new contribution must establish:

- [Influence functions](https://proceedings.mlr.press/v70/koh17a.html): local approximations to behavioral changes under training-example reweighting.
- [Memorization and generalization](https://proceedings.neurips.cc/paper/2020/hash/1e14bfe2714193e7af5abc64ecbd6b46-Abstract.html): memorization of long-tail examples can help generalization.
- [Influence Graph](https://arxiv.org/abs/2111.14309): influence between examples has already been used for backdoor detection.
- [What question do influence functions answer?](https://arxiv.org/abs/2209.05364): distinctions between local estimates and removal followed by retraining.
- [LLM generalization with influence functions](https://arxiv.org/abs/2308.03296): large-model attribution and EK-FAC approximations.
- [CLUES](https://arxiv.org/abs/2507.03004): training utility measured against trusted reference data, providing a possible comparison.

Project code uses the [MIT license](LICENSE). Terms for upstream data, models, and dependencies are documented in the [third-party notices](THIRD_PARTY_NOTICES.md). Historical release inventories and submission materials apply only to the archived version; this reorganization does not recertify their release claims.
