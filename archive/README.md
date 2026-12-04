# Historical Working Tree

`legacy/` preserves all 109 files from before the reorganization, with their internal paths and contents unchanged. Original versions of components reused in the active tree are also retained here. [manifest.json](manifest.json) records the source commit and each file's SHA-256 hash. To verify preservation, run this command from the repository root:

```bash
python scripts/check_archive.py
```

All original files are retained, and Git history has not been rewritten. Missing private research backups, raw corpora, and models are not included in this archive.

## Entry Points

- [Original README](legacy/README.md): the project entry point before reorganization.
- [Main experimental protocol](legacy/coling2027/README.md) and [results](legacy/coling2027/RESULTS.md).
- [Removal controls](legacy/coling2027/removal_controls/RESULTS.md) and [in-depth audits](legacy/coling2027/deep_audit/FINDINGS.md).
- [Earlier reproduction attempts and failure records](legacy/rebuttal/FINDINGS.md).
- [Original data inventory](legacy/docs/DATA.md) and [historical third-party notices](legacy/THIRD_PARTY_NOTICES.md).
- [Current reuse inventory](../docs/REUSE.md): component destinations and reuse decisions.

## Execution Limits

Interpret relative paths in historical commands with `archive/legacy/` as the original repository root. To import historical modules, set `PYTHONPATH=.` in that directory and use a separate environment matching the old protocol. This avoids the active package's editable installation shadowing the old package. Historical scripts may still require missing inputs, CUDA, external checkouts, or older dependencies.

The original release inventory, repository verifier, and submission PDF are historical materials. This archive has no separate `.git` directory. The old verifier cannot certify either the reorganized repository root or the archive directory. Historical release statements do not establish that the current version has passed a release audit.

Broken links to private logs, figures, or checkpoints in historical documents are preserved as part of the original record. Write new experiments to the main tree's `outputs/` directory. To modify an old implementation, derive a new file from it and record its source rather than overwriting the archive.
