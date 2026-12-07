"""Capacity x node-density grid (Fig. 4, Table 5)."""
import pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S

bank = S.load_bank()
rows = []
for C in (1, 2, 3, 4):
    for ln in (0.1, 0.2, 0.5):
        cfg = S.Config(C=C, lambda_n=ln)
        for arch in ("centralized", "distributed"):
            for tr in ("base", "pa_closed"):
                for r in range(N_RUNS):
                    rows.append({"C": C, "lambda_n": ln, "arch": arch, "treatment": tr,
                                 "run": r, **S.run_one(cfg, arch, tr, bank, r)})
        print(f"C={C} lambda_n={ln} done")
pd.DataFrame(rows).to_csv(f"{RAW}/capacity_density.csv", index=False)
print("wrote results/raw/capacity_density.csv")
