"""Fixed-AUC, varying-ECE study (Fig. 6) and the four-treatment ablation (Table 7)."""
import pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S

SCALES = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
cfg = S.Config()
rows = []
for sc in SCALES:
    bank = S.load_bank(scale=sc); met = bank.metrics()
    for arch in ("centralized", "distributed"):
        for tr in ("pa_open", "pa_closed"):
            for r in range(N_RUNS):
                rows.append({"scale": sc, "ECE": met["ECE"], "AUC": met["AUC"], "arch": arch,
                             "treatment": tr, "run": r, **S.run_one(cfg, arch, tr, bank, r)})
    print(f"scale {sc} done")
bank = S.load_bank(); met = bank.metrics()
for arch in ("centralized", "distributed"):
    for tr in ("shuffled", "removed"):
        for r in range(N_RUNS):
            rows.append({"scale": 1.0, "ECE": met["ECE"], "AUC": 0.5 if tr == "shuffled" else float("nan"),
                         "arch": arch, "treatment": tr, "run": r, **S.run_one(cfg, arch, tr, bank, r)})
pd.DataFrame(rows).to_csv(f"{RAW}/ece_sweep.csv", index=False)
print("wrote results/raw/ece_sweep.csv")
