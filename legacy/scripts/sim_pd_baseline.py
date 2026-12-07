"""Step 2: conventional detection-probability (SNR-based) scheduling versus the
learned confidence, open and closed loop, C = 2, Pd in {1.0, 0.9}."""
import pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S

bank = S.load_bank()
rows = []
for Pd in (1.0, 0.9):
    cfg = S.Config(Pd=Pd)
    for arch in ("centralized", "distributed"):
        for tr in ("base", "pd_open", "pd_closed", "pa_open", "pa_closed"):
            for r in range(N_RUNS):
                rows.append({"arch": arch, "treatment": tr, "Pd": Pd, "run": r,
                             **S.run_one(cfg, arch, tr, bank, r)})
pd.DataFrame(rows).to_csv(f"{RAW}/pd_baseline.csv", index=False)
print("wrote results/raw/pd_baseline.csv")
