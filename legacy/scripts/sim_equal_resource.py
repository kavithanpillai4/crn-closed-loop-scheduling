"""Equal-resource control (review, Reviewer 2 Comment 4).
For each architecture, the age-based scheduler receives the sensing feedback of
Eq. (13) with its maximum gain G raised until its mean allocated sensing budget
(summed effective-SNR gain per CPI) equals that of PA Closed-loop at G = 4 dB.
G is found by bisection at Pd = 1.0 and then used at both Pd values."""
import numpy as np, pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S

bank = S.load_bank()

def budget(arch, tr, G, Pd=1.0):
    cfg = S.Config(sensing_gain_db=G, Pd=Pd)
    return np.mean([S.run_one(cfg, arch, tr, bank, r)["mean_gain_db_per_cpi"] for r in range(N_RUNS)])

rows = []
for arch in ("centralized", "distributed"):
    target = budget(arch, "pa_closed", 4.0)
    lo, hi = 4.0, 12.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if budget(arch, "base_fb", mid) < target else (lo, mid)
    G_match = round(0.5 * (lo + hi), 3)
    print(f"{arch}: PA Closed-loop budget {target:.3f} dB/CPI -> matched G = {G_match} dB")
    for Pd in (1.0, 0.9):
        for tr, G in (("pa_closed", 4.0), ("base_fb", 4.0), ("base_fb_matched", G_match)):
            cfg = S.Config(sensing_gain_db=G, Pd=Pd)
            sim_tr = "base_fb" if tr.startswith("base_fb") else tr
            for r in range(N_RUNS):
                rows.append({"arch": arch, "Pd": Pd, "condition": tr, "G_dB": G, "run": r,
                             **S.run_one(cfg, arch, sim_tr, bank, r)})
pd.DataFrame(rows).to_csv(f"{RAW}/equal_resource.csv", index=False)
print("wrote results/raw/equal_resource.csv")
