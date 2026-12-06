# Reusable Historical Classification Baseline

`run.py` was extracted from `archive/legacy/coling2027/run.py`. It retains binary-classification training, PD / NLL / token-statistic scoring, calibration, fixed-budget removal, and retraining from the same base model to provide controls for new research.

It does not implement memorization estimation, capability-transfer probes, influence, cross-fitting, clean-label attacks, or group interventions. The runner uses CUDA, BF16 training, and FLAN-T5-style single-token label readout.

```bash
python -m pip install -e '.[models]'
python -m experiments.sentiment.run --help
python -m experiments.sentiment.run \
  --dataset imdb --attack cf --n 1000 --rate 0.05 --seed 42 \
  --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab \
  --remove PD_observed,base_label_NLL,random,oracle --budget 0.05
```

SST-2 uses a separately obtained HiddenKiller checkout pinned to the documented revision:

```bash
python -m experiments.sentiment.run \
  --dataset sst2 --attack scpn --n 6000 --rate 0.05 --seed 42 \
  --hidden-killer-root /path/to/HiddenKiller \
  --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab
```

Outputs default to `outputs/sentiment/{results,checkpoints}/`; use `--output-root` to change this. If no model revision is supplied, the runner resolves and records the current revision. Pin it explicitly for formal comparisons. Use a different `--tag` when changing training settings: the historical run ID does not encode every hyperparameter, and a completed run with the same ID is skipped.

The reorganization changed imports, output paths, the set of code files hashed in the manifest, and external data paths. It also removed the hard-coded `/workspace` cache location. The unavailable released Z-Score is always omitted and recorded in `omitted_baselines`. The new default run therefore does not reproduce every historical method. TokenZScore remains a document-frequency token statistic and is not equivalent to the original authors' full defense.

See the [archive index](../../archive/README.md) and [historical protocol](../../archive/legacy/coling2027/README.md) for data availability and training assumptions. Pinned historical dependencies remain in the [archived requirements](../../archive/legacy/coling2027/requirements.txt); reconstruction of that GPU environment has not been verified during this reorganization.

Removal arms with the same budget retain the same number of examples and use the same training schedule. The model trained without removal has a different number of update steps. Calibration on independent clean data does not automatically guarantee the training-set false-positive rate. New research needs its own development splits and budget controls; this baseline alone does not establish a completed causal experiment.
