"""Leak-free: Fig. 3 (error CDF), Fig. 5 (AoI over time), Table 8 (calibration
of scheduled reports) and the variance-mitigation test (EMA smoothing)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import RAW, TAB, FIG, N_RUNS
import crn_sim as S
from setup_obs import run, D

LAB = {"base": "Age-based", "pa_open": "PA Open-loop", "pa_closed": "PA Closed-loop"}
traces = {}
for Pd in (1.0, 0.9):
    cfg = S.Config(Pd=Pd)
    for arch in ("centralized", "distributed"):
        for tr in ("base", "pa_open", "pa_closed"):
            traces[(Pd, arch, tr)] = [run(cfg, arch, tr, r, trace=True) for r in range(N_RUNS)]

# Fig. 3: empirical CDF of per-target error
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True)
for ax, arch in zip(axs, ("centralized", "distributed")):
    for tr, c in (("base", "C0"), ("pa_open", "C1"), ("pa_closed", "C2")):
        for Pd, ls in ((1.0, "-"), (0.9, "--")):
            e = np.sort(np.concatenate([o["err_samples"] for o in traces[(Pd, arch, tr)]]))
            ax.plot(e, np.arange(1, e.size + 1) / e.size, ls, c=c, lw=1,
                    label=f"{LAB[tr]}, $P_d$={Pd}")
    ax.set_xscale("log"); ax.set_xlabel("Tracking error (m)"); ax.set_title(arch.capitalize())
    ax.grid(alpha=0.3, which="both")
axs[0].set_ylabel("Empirical CDF"); axs[1].legend(fontsize=5, loc="lower right")
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_error_cdf.png", dpi=300); plt.close()

# Fig. 5: mean AoI over the first 30 s (Pd = 1)
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
t = np.arange(300) * 0.1
for ax, arch in zip(axs, ("centralized", "distributed")):
    for tr in ("base", "pa_open", "pa_closed"):
        a = np.mean([o["aoi_series"][:300] for o in traces[(1.0, arch, tr)]], 0)
        ax.plot(t, a, lw=1, label=LAB[tr])
    ax.set_xlabel("Time (s)"); ax.set_title(arch.capitalize()); ax.grid(alpha=0.3)
axs[0].set_ylabel("Mean AoI (s)"); axs[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig(f"{FIG}/fig5_aoi.png", dpi=300); plt.close()

# Table 8: calibration of the scheduled reports
k_test = np.load(f"{D}/kappa_test.npy").ravel(); y_test = np.load(f"{D}/y_test.npy").ravel()
rows = [{"set": "offline test split", "condition": "-", "positive_rate": y_test.mean(),
         "ECE_%": 100 * S.ece(k_test, y_test), "AUC": S.auc(k_test, y_test), "n": y_test.size}]
for arch in ("centralized", "distributed"):
    for tr in ("pa_open", "pa_closed"):
        k = np.concatenate([o["sel_kappa"] for o in traces[(1.0, arch, tr)]])
        y = np.concatenate([o["sel_d"] for o in traces[(1.0, arch, tr)]]).astype(int)
        pr = y.mean(); pr_off = y_test.mean()
        rows.append({"set": arch, "condition": tr, "positive_rate": pr, "ECE_%": 100 * S.ece(k, y),
                     "AUC": S.auc(k, y), "n": y.size,
                     "prior_logodds_shift": np.log(pr / (1 - pr)) - np.log(pr_off / (1 - pr_off))})
t8 = pd.DataFrame(rows); t8.to_csv(f"{TAB}/table8_scheduled_calibration.csv", index=False)
print(t8.round(4).to_string(index=False))

# Variance mitigation: EMA smoothing of the open-loop confidence (distributed)
rows = []
for a in (None, 0.1, 0.3, 0.5):
    cfg = S.Config(ema_alpha=a)
    for r in range(N_RUNS):
        rows.append({"ema_alpha": "none" if a is None else a, "run": r,
                     **{k: v for k, v in run(cfg, "distributed", "pa_open", r).items()}})
em = pd.DataFrame(rows); em.to_csv(f"{RAW}/ema_smoothing.csv", index=False)
print(em.groupby("ema_alpha").median_err.agg(["mean", lambda x: S.mean_ci(x)[1]]).round(2))
