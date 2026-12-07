"""Step 4: the main comparison repeated with an explicit Kalman filter and
SNR-dependent position measurements in place of the surrogate error model."""
import pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S
import crn_kf as KF

G_MATCH = {"centralized": 4.416, "distributed": 5.229}   # from sim_equal_resource.py
bank = S.load_bank()
rows = []
for Pd in (1.0, 0.9):
    for arch in ("centralized", "distributed"):
        conds = [("base", "base", 4.0), ("pa_open", "pa_open", 4.0), ("pa_closed", "pa_closed", 4.0),
                 ("base_fb_matched", "base_fb", G_MATCH[arch]),
                 ("pd_open", "pd_open", 4.0), ("pd_closed", "pd_closed", 4.0)]
        for name, tr, G in conds:
            cfg = S.Config(Pd=Pd, sensing_gain_db=G)
            for r in range(N_RUNS):
                rows.append({"arch": arch, "Pd": Pd, "condition": name, "run": r,
                             **KF.run_one_kf(cfg, arch, tr, bank, r)})
        print(f"Pd={Pd} {arch} done")
pd.DataFrame(rows).to_csv(f"{RAW}/kalman.csv", index=False)
print("wrote results/raw/kalman.csv")
