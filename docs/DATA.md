# Available Data and Construction Entry Points

## Files Present in This Checkout

This working tree contains code and aggregate statistics. No raw corpora, generated paraphrases, per-example predictions, influence matrices, model weights, or external data checkouts were found during reorganization. Private backups mentioned in historical documents have not been copied or recovered.

| File | Contents | Reuse scope |
| --- | --- | --- |
| [data_statistics.csv](data_statistics.csv) | Training, calibration, and test counts, seeds, and poison counts for 42 historical main runs | Check experiment scale and protocol; no example IDs or text |
| [detection_by_seed.csv](aggregate_results/detection_by_seed.csv) | Aggregate detection metrics by score, seed, and budget | Historical baselines; insufficient to recompute per-example influence or new conditional breakdowns |
| [calibration_by_seed.csv](aggregate_results/calibration_by_seed.csv) | Historical thresholds, erroneous training removals, and independent test false positives | Check calibration limits; thresholds do not transfer automatically to new scoring functions |
| [removal_by_seed.csv](aggregate_results/removal_by_seed.csv) | Historical removal counts, ASR, and clean accuracy | Check intervention outcomes; does not include every subsequent experiment |

All four CSVs are byte-for-byte identical to their archived originals. They report historical experiments, not new research results. Complete aggregate tables for later NLL and confidence controls are in the [historical report](../archive/legacy/coling2027/removal_controls/RESULTS.md).

## Reconstructible Sources

[data_learning_dynamics/data.py](../data_learning_dynamics/data.py) retains the traceable historical data recipe:

| Dataset | Pinned source | Scope |
| --- | --- | --- |
| IMDB | `stanfordnlp/imdb` revision `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` | English binary classification; sampling from the original training split, separate calibration and test roles from the official test split, and CF-prefix dirty-label construction |
| SST-2 / SCPN | HiddenKiller commit `a08e959e228327baa0c2906bf943e99a3c89961c` | Reads the authors' aligned clean / SCPN files and resamples poisoning from negative-class examples; does not fully reproduce the original attack training protocol |

Call `make_data(dataset, n, rate, seed, attack, hidden_killer_root=None)` to obtain `train`, `clean_train`, `calibration`, `test`, `triggered`, and `provenance`. The fields `is_poison` and `original_label` are experimental ground truth; detection scores should receive only information permitted by the evaluation setting.

Obtain the HiddenKiller checkout separately, pin it to the commit above, and pass `--hidden-killer-root /path/to/HiddenKiller`. The default location is `external/HiddenKiller` under the repository root. IMDB is fetched through datasets on first use. These sources have not been downloaded or bundled in the main repository.

The retained recipe includes balanced sampling, stable source IDs, deduplication using normalized text, and deduplication across roles. Its main limits are a fixed positive attack target and no separate hyperparameter-development split within the current held-out data. The triggered test set is a derived view of the original test set, not independent new data. The semantic validity of SCPN rewrites was not reassessed during this reorganization.

## Handling Historical Data

Source mappings for the old instruction-format sentiment mixture are incomplete. Historical GSM8K results have padding, response-mask, and budget confounds. If these files are recovered later, audit their provenance and run identities before combining them with new experiments.

The original full inventory is preserved in [archive/legacy/docs/DATA.md](../archive/legacy/docs/DATA.md). Counts of artifacts that once existed locally do not establish their presence in the current checkout.

## Data Still Needed for the New Research

- Matched conditions covering legitimate long-tail examples, independent mislabels, duplicates, and successfully installed backdoors.
- Separate development, trusted-query, threshold-calibration, and final-test roles.
- Controlled queries with the same semantics but different forms, and different semantics but shared forms, with recorded validity checks.
- Paired records of individual and group intervention choices, actual retraining outputs, and influence estimates.

These data have not yet been generated. Aggregate CSVs cannot replace them. Store new examples, caches, outputs, and weights in the ignored `data/`, `cache/`, `outputs/`, or `external/` directories. Upstream terms are documented in the [third-party notices](../THIRD_PARTY_NOTICES.md).
