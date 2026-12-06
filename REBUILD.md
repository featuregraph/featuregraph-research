# Rebuild handoff: research studies

This is the study record, not the Qwen application. Start with the study table in [README.md](README.md). Select the exact commit or release cited by the target study, and read that revision's package metadata before installing. Use one venv per revision to avoid importing a different checkout under the same package name.

From a clean checkout in Python 3.12: `python -m pip install -e ".[dev]"` and `python -m pytest`. Record the revision and resolved dependencies. Tests are a baseline, not a substitute for running each study. For a released result use the immutable release referenced by the README, not an editable checkout of a different revision.

- BIDMC, TEP and CLaP: begin at the linked researcher-input and generated-study notebooks. Read the paired study record for dataset version, selection, declared rules, and comparison method. Execute in order with the selected venv's kernel; do not assume saved notebook cells ran on this revision.
- PhysioNet wearable protocol: begin with `python scripts/run_physionet_wearable_protocol_study.py --help`, the study's contract and its focused test. Protocol labels come from the external protocol, not model inference.
- Replica/mechanism study: use the documented `scripts/run_replica_mechanism_fidelity_study.py` entry point and its associated study record, not the published figure as input.

Use a separate output directory or disposable checkout. Preserve committed reference artifacts. External datasets and method packages require network/cache and their own terms; use the README's cache instructions. Log source revisions, input hashes, environment, exact commands and checks. Report missing data and unresolved output differences plainly. No full study rerun is implied by this guide.
