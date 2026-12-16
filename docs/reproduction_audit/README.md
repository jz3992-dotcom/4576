# Reproduction audit (November 2, 2026)

Files in this folder were written when the full run finished (original notes in Chinese):

- `baseline_metric_audit.json` — R²_OOS recomputed independently from the saved test
  predictions, in total and by year, for each model. It matches
  `results/replication/tables/table1_r2_oos.csv` to within 3e-14 percentage points.
- `validation_report.json` — completeness checks: 30 refits per model, 12 test months and
  144 validation months per refit, finite predictions, unique stock-months, grid sizes
  (ENet+H 7, GBRT+H 4, NN1 6 points per refit).
- `BASELINE_REPRODUCTION_AUDIT_20261102.txt`, `AUDIT_NOTICE.txt` — implementation audit
  against the paper. Findings (summarized in English in the main README, "Known
  differences"): NN1 batch-norm/ReLU order, rank-transform formula, LightGBM histogram
  splits and Huber gradient scale for GBRT+H. The run was not repeated after the audit;
  results are reported as produced.
- `FIX_NOTES_20261211.txt` — follow-up before the final submission (original notes in
  Chinese): fixed and ruled out the Huber gradient-scale gap for GBRT+H (proved it cannot
  explain the negative R², since LightGBM's leaf Newton step is scale-invariant under the
  default `lambda_l2=0`; see `report/replication_report.md` §5.3 and
  `tests/test_units.py`); added `scripts/ablate_gbrt.py` to isolate the remaining
  candidates (histogram approximation, tree count, a scikit-learn exact-split cross-check)
  on the real data, which this follow-up could not access; investigated the Top-1000 R²
  shortfall (§5.6); removed the duplicate `scripts/01_get_data_standalone.py`.
