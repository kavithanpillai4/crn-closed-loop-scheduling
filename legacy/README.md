# Legacy material (withdrawn results)

This folder documents the correction made during review. It is **not** used for any
result in the revised paper.

* `scripts/` – the earlier experiment scripts. They draw the confidence from the
  held-out test outputs **conditioned on the realized detection outcome**
  (`kappa_mode="conditioned"`). Because the dataset's labels are random draws at a
  given SNR, this passed information about the outcome to the scheduler. The
  results they produce are withdrawn.
* `scripts/sim_leakage.py` and `results_raw/leakage.csv` – the comparison that
  measured the effect of this leakage.
* `results_raw/`, `results_tables/` – outputs of those scripts.
* `conf_outputs/main/` – the held-out outputs of the original training run.

To run a legacy script, copy it into `scripts/` first.
