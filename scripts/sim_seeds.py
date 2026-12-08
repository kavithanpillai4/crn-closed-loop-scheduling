"""Variability across independent training runs of the perception pipeline
(review, Reviewer 2 Comment 5). For each training seed, the key scheduling
experiments are repeated with that run's classifier outputs on generated
observations: age-based baseline, PA Open-loop, PA Closed-loop and the
equal-budget control (gain re-matched for that seed), both architectures,
surrogate error model and Kalman filter, P_d = 1, 20 paired runs.
Usage: python sim_seeds.py 1234 1235 1236"""
import sys, os, numpy as np, pandas as pd
from _paths import ROOT, RAW, N_RUNS
import crn_sim as S
import crn_kf as KF

seeds = [int(s) for s in sys.argv[1:]] or [1234, 1235, 1236]
out_csv = f"{RAW}/seeds.csv"
rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
done = {r["train_seed"] for r in rows}

for seed in seeds:
    if seed in done:
        print("seed", seed, "already in seeds.csv"); continue
    D = f"{ROOT}/conf_outputs/seed{seed}"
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
        print(f"seed {seed} {arch}: PA-CL budget {target:.2f} dB/CPI, matched G = {G_MATCH[arch]} dB")

    for model, fn in (("surrogate", S.run_one), ("kalman", KF.run_one_kf)):
        for arch in ("centralized", "distributed"):
            for name, tr, G in (("base", "base", 4.0), ("pa_open", "pa_open", 4.0),
                                ("pa_closed", "pa_closed", 4.0), ("base_fb_matched", "base_fb", G_MATCH[arch])):
                cfg = S.Config(Pd=1.0, sensing_gain_db=G)
                for r in range(N_RUNS):
                    o = fn(cfg, arch, tr, bank, r, **MODE)
                    rows.append({"train_seed": seed, "model": model, "arch": arch, "condition": name,
                                 "G_dB": G, "run": r, **{k: v for k, v in o.items() if np.isscalar(v)}})
        print("seed", seed, model, "done")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
print("wrote", out_csv)
