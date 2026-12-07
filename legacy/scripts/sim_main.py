"""Main operating point (C = 2, 12 targets, lambda_n = 0.5), Pd in {1.0, 0.9}.
Writes one row per (architecture, treatment, Pd, run) to results/raw/main.csv.
Feeds Tables 3, 4 and 6, Figs. 2, 3 and 5, and the equal-resource comparison."""
import pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S

TREATMENTS = ("base", "pa_open", "pa_closed", "base_fb")
bank = S.load_bank()
rows = []
for Pd in (1.0, 0.9):
    cfg = S.Config(Pd=Pd)
    for arch in ("centralized", "distributed"):
        for tr in TREATMENTS:
            for r in range(N_RUNS):
                rows.append({"arch": arch, "treatment": tr, "Pd": Pd, "run": r,
                             **S.run_one(cfg, arch, tr, bank, r)})
        print(f"Pd={Pd} {arch} done")
pd.DataFrame(rows).to_csv(f"{RAW}/main.csv", index=False)
print("wrote results/raw/main.csv")
