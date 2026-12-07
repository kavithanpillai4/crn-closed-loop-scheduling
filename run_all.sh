#!/usr/bin/env bash
# Regenerates every raw result, table and figure of the revised paper from scratch.
# All runs use observation-level confidence (conf_outputs/seed1234/obs_bank.npz).
set -euo pipefail
cd "$(dirname "$0")/scripts"
python sim_observation.py && python make_observation_tables.py   # Tables 3, 4, 6, 10
python obs_traces.py                                              # Table 8, EMA test
python obs_capacity.py                                            # Table 5
python obs_ece.py                                                 # Table 7, Fig. 6 data
python obs_branches.py                                            # CNN / LSTM / fused, threshold tuning
python obs_sensitivity.py                                         # Table 9
python make_obs_latex.py                                          # all tables as LaTeX
python make_figures.py                                            # Figs. 2-6 (final, IEEE style)
cd .. && python -m pytest -q tests
( cd results/raw && sha256sum *.csv > ../../MANIFEST.sha256 )
echo "All results regenerated. Checksums in MANIFEST.sha256"
