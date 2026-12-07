"""Leak-free Fig. 2: utilized uplink capacity over time (C = 2, Pd = 1)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import FIG, N_RUNS
import crn_sim as S
from setup_obs import run

LAB = {"base": "Age-based", "pa_open": "PA Open-loop", "pa_closed": "PA Closed-loop"}
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
t = np.arange(300) * 0.1
for ax, arch in zip(axs, ("centralized", "distributed")):
    for tr in ("base", "pa_open", "pa_closed"):
        u = np.mean([run(S.Config(), arch, tr, r, trace=True)["util_series"][:300] for r in range(N_RUNS)], 0)
        k = 10; us = np.convolve(u, np.ones(k) / k, mode="same")
        ax.plot(t, us, lw=1, label=LAB[tr])
    ax.axhline(2, c="k", ls=":", lw=0.8); ax.set_ylim(0, 2.2)
    ax.set_xlabel("Time (s)"); ax.set_title(arch.capitalize()); ax.grid(alpha=0.3)
axs[0].set_ylabel("Delivered reports per CPI"); axs[1].legend(fontsize=6)
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_utilization.png", dpi=300)
print("ok")
