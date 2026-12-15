# COMP 3710 — EVSE feature selection

H M Wasequzzaman Dip | Individual project | December 14, 2026

This is the revised COMP 3710 scope: direct simulated annealing and hill climbing with random restarts, compared with all-feature Random Forest and training-only importance top-k. It is separate from the COMP 4910 dashboard, SHAP, LLM, and database. Offline research only.

## Run
Use CPython 3.13.5 (tested on Linux x86-64). Internet is needed only to install packages. From the extracted folder:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python project.py --show-results
python project.py --workers 4 --output reproduced
python verify.py reproduced
python demo.py
```

On Windows use `py -3.13 -m venv .venv` and `.venv\Scripts\activate` instead. Use `--workers 1` for a low-resource computer. All seeds are deterministic; elapsed times depend on hardware. The full run performs 1,025 fits (1,000 search fits, 5 importance fits, 20 final fits). No API or server is necessary. The bundled CSV is the exact provided input; no external dataset download is required. The `--output` option keeps the saved original results intact. `--show-results` reads saved results, not a new run.

## Files
- `Report.pdf`: six-page IEEE-format report.
- `project.py`: data cleaning, split, local search, baseline, evaluation.
- `verify.py`: checks budgets, matched feature counts, paired thresholds, confusion matrices and subset validity.
- `demo.py`: retrains seed 11 SA model and predicts five held-out example rows; this is not live monitoring.
- `EVSE-B-HPC-Kernel-Events-Combined.csv`: original input with two schemas.
- `requirements.txt`: pinned Python packages.
- `results/`: dataset audit, per-seed metrics, aggregate results, selected feature lists and complete search trace.

## Experiment choices
The embedded header is normalized by name; only common nonmetadata numerical counters are eligible. Rows without valid binary labels or numeric elapsed time are dropped. Time and attack metadata are used only for grouping/labels, never predictors. Keep counters with >=95% finite numeric training values and >1 training value; fill missing values with training medians. Fixed split seed 3710; groups are contiguous metadata runs and elapsed 60-second bins with resets, not verified independent sessions. Stratify proxy groups by class into approximately 60/20/20 train/validation/test. All methods use the same split. See `results/dataset.json` for actual sizes. RF: 10 trees, depth 7, minimum leaf 2, square-root feature sampling, single thread, paired seed. Both searches start from the same half-size random subset, use one-bit flips, objective F1 minus 0.025 times fraction of features, retain the best visited mask. SA T0=0.015 and cooling 0.95; hill-climbing restarts at fits 26, 51, 76. These settings were chosen before test evaluation, not tuned using test results. Importance ranking fits training only. Final forests fit train+validation with frozen preprocessing and masks. Timing is median of five warmed prediction batches divided by row count. Only held-out test results are used to assess the target.

## Verification and limitations
`python verify.py` verifies the bundled outputs. The target uses unrounded scores: reduction >=20%, F1 delta >=0, recall delta >=-0.02. Proxy blocks can share an underlying recording; this is not proof of generalization to unseen sessions, attack families or EVSE hardware. Test records are from the same source. The included shallow forest is a fixed computational choice, not an optimized production model. Timing excludes input collection and preprocessing. This experiment was executed in the available environment; an independent clean-machine installation has not been verified. Review and run the code yourself before submission, and follow the course's AI-assistance/disclosure rules.
