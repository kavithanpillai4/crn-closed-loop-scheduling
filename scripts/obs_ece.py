"""Leak-free: fixed-AUC re-tempering (Fig. 6) and confidence-treatment
ablation (Table 7), in open AND closed loop (Reviewer 2 Comment 5)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import RAW, TAB, FIG, N_RUNS
import crn_sim as S
from setup_obs import run, obs, D

k_test = np.load(f"{D}/kappa_test.npy").ravel(); y_test = np.load(f"{D}/y_test.npy").ravel()
SCALES = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
cfg = S.Config()
rows = []
for sc in SCALES:
    kb = S.KappaBank(k_test, y_test, sc); met = kb.metrics(); ob_s = obs(scale=sc)
    for arch in ("centralized", "distributed"):
        for tr in ("pa_open", "pa_closed"):
            for r in range(N_RUNS):
                rows.append({"scale": sc, "ECE": met["ECE"], "AUC": met["AUC"], "arch": arch,
                             "treatment": tr, "run": r, **run(cfg, arch, tr, r, ob_=ob_s)})
for arch in ("centralized", "distributed"):
    for tr in ("shuffled", "shuffled_fb", "removed", "base_fb"):
        for r in range(N_RUNS):
            rows.append({"scale": 1.0, "ECE": np.nan, "AUC": np.nan, "arch": arch, "treatment": tr,
                         "run": r, **run(cfg, arch, tr, r)})
raw = pd.DataFrame(rows); raw.to_csv(f"{RAW}/obs_ece.csv", index=False)
g = (raw.groupby(["scale", "arch", "treatment"])
        .agg(ECE=("ECE", "first"), AUC=("AUC", "first"), median_err=("median_err", "mean"),
             ci=("median_err", lambda x: S.mean_ci(x)[1])).reset_index())
g.to_csv(f"{TAB}/table7_fig6_obs.csv", index=False)
print(g.round(3).to_string(index=False))
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0))
for ax, arch in zip(axs, ("centralized", "distributed")):
    for tr, mk, lab in (("pa_open", "o--", "PA Open-loop"), ("pa_closed", "s-", "PA Closed-loop")):
        d = g[(g.arch == arch) & (g.treatment == tr)].sort_values("scale")
        ax.errorbar(d.scale, d.median_err, yerr=d.ci, fmt=mk, ms=3, lw=1, capsize=2, label=lab)
    for tr, ls, lab in (("shuffled", ":", "Shuffled, open loop"), ("shuffled_fb", "-.", "Shuffled, closed loop")):
        ax.axhline(g[(g.arch == arch) & (g.treatment == tr)].median_err.iloc[0], c="gray", ls=ls, lw=0.8, label=lab)
    ax.axvline(1.0, c="k", lw=0.6, ls="--"); ax.set_xscale("log")
    d = g[(g.arch == arch) & (g.treatment == "pa_closed")].sort_values("scale")
    ax.set_xticks(d.scale); ax.set_xticklabels([f"{s:g}\n({100*e:.1f}%)" for s, e in zip(d.scale, d.ECE)], fontsize=6)
    ax.minorticks_off(); ax.set_xlabel("Logit scale s (ECE %)", fontsize=7)
    ax.set_title(arch.capitalize(), fontsize=9); ax.grid(alpha=0.3); ax.legend(fontsize=5)
axs[0].set_ylabel("Median tracking error (m)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig6_ece_sweep.png", dpi=300)
