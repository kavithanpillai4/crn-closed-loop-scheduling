"""Step 5: one-at-a-time sensitivity of the surrogate error model and the
feedback parameters (C = 2, 12 targets, Pd = 1.0). Nominal values in brackets:
g_CV [1.015], g_CT [1.09], k_upd [0.45], e_floor [1.0], e_max [50],
sensing_gain_db [4], eta [0.65], beta [0.20]."""
import pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S

SWEEPS = {
    "g_CV": [1.005, 1.015, 1.03],
    "g_CT": [1.05, 1.09, 1.15],
    "k_upd": [0.25, 0.45, 0.65],
    "e_floor": [0.1, 0.5, 1.0, 2.0],
    "e_max": [25.0, 50.0, 100.0],
    "sensing_gain_db": [0.0, 2.0, 4.0, 6.0, 8.0],
    "eta": [0.3, 0.65, 0.9],
    "beta": [0.05, 0.20, 0.5],
}
FEEDBACK_ONLY = {"sensing_gain_db", "eta", "beta"}
bank = S.load_bank()
rows = []
for par, vals in SWEEPS.items():
    for v in vals:
        cfg = S.Config(**{par: v})
        trs = ("base_fb", "pa_closed") if par in FEEDBACK_ONLY else ("base", "base_fb", "pa_open", "pa_closed")
        for arch in ("centralized", "distributed"):
            for tr in trs:
                for r in range(N_RUNS):
                    rows.append({"param": par, "value": v, "arch": arch, "treatment": tr, "run": r,
                                 **S.run_one(cfg, arch, tr, bank, r)})
    print(par, "done")
pd.DataFrame(rows).to_csv(f"{RAW}/sensitivity.csv", index=False)
print("wrote results/raw/sensitivity.csv")
