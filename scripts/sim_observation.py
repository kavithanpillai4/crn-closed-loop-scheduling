"""Leak-free evaluation (review, Reviewer 2 Comment 2).
The confidence of every report is the trained classifier's output on a freshly
generated observation at the target's current effective SNR
(conf_outputs/seed1234/obs_bank.npz); it never depends on the detection
outcome. Runs the surrogate error model and the Kalman-filter model."""
import numpy as np, pandas as pd
from _paths import ROOT, RAW, N_RUNS
import crn_sim as S
import crn_kf as KF

D = f"{ROOT}/conf_outputs/seed1234"
bank = S.load_bank(folder=D)
ob = S.ObservationBank(f"{D}/obs_bank.npz")
MODE = dict(kappa_mode="observation", obs_bank=ob)

def budget(arch, tr, G):
    cfg = S.Config(sensing_gain_db=G)
    return np.mean([S.run_one(cfg, arch, tr, bank, r, **MODE)["mean_gain_db_per_cpi"] for r in range(N_RUNS)])

G_MATCH = {}
for arch in ("centralized", "distributed"):
    target, lo, hi = budget(arch, "pa_closed", 4.0), 4.0, 12.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if budget(arch, "base_fb", mid) < target else (lo, mid)
    G_MATCH[arch] = round(0.5 * (lo + hi), 3)
    print(f"{arch}: PA-CL budget {target:.2f} dB/CPI, matched G = {G_MATCH[arch]} dB")

rows = []
for model, fn in (("surrogate", S.run_one), ("kalman", KF.run_one_kf)):
    for Pd in (1.0, 0.9):
        for arch in ("centralized", "distributed"):
            conds = [("base", "base", 4.0), ("pa_open", "pa_open", 4.0), ("pa_closed", "pa_closed", 4.0),
                     ("base_fb_matched", "base_fb", G_MATCH[arch]), ("pd_open", "pd_open", 4.0),
                     ("pd_closed", "pd_closed", 4.0), ("shuffled", "shuffled", 4.0),
                     ("shuffled_fb", "shuffled_fb", 4.0)]
            for name, tr, G in conds:
                cfg = S.Config(Pd=Pd, sensing_gain_db=G)
                for r in range(N_RUNS):
                    out = fn(cfg, arch, tr, bank, r, kappa_mode="observation", obs_bank=ob)
                    rows.append({"model": model, "arch": arch, "Pd": Pd, "condition": name,
                                 "G_dB": G, "run": r, **out})
            print(model, Pd, arch, "done")
pd.DataFrame(rows).to_csv(f"{RAW}/observation.csv", index=False)
print("wrote results/raw/observation.csv")
