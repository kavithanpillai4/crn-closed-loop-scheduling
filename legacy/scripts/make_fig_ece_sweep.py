import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import RAW, TAB, FIG
import crn_sim as S

raw = pd.read_csv(f"{RAW}/ece_sweep.csv")
g = (raw.groupby(["scale", "arch", "treatment"])
        .agg(ECE=("ECE", "first"), median_err=("median_err", "mean"),
             ci=("median_err", lambda x: S.mean_ci(x)[1])).reset_index())
g.to_csv(f"{TAB}/fig6_table7_ece_sweep.csv", index=False)
print(g.round(3).to_string(index=False))
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0))
for ax, arch in zip(axs, ("centralized", "distributed")):
    for tr, mk, lab in (("pa_open", "o--", "PA Open-loop"), ("pa_closed", "s-", "PA Closed-loop")):
        d = g[(g.arch == arch) & (g.treatment == tr)].sort_values("scale")
        ax.errorbar(d.scale, d.median_err, yerr=d.ci, fmt=mk, ms=3, lw=1, capsize=2, label=lab)
    sh = g[(g.arch == arch) & (g.treatment == "shuffled")].median_err.iloc[0]
    ax.axhline(sh, c="gray", ls=":", label="Shuffled (AUC = 0.5)")
    ax.axvline(1.0, c="k", lw=0.6, ls="--"); ax.set_xscale("log")
    d = g[(g.arch == arch) & (g.treatment == "pa_closed")].sort_values("scale")
    ax.set_xticks(d.scale)
    ax.set_xticklabels([f"{s:g}\n({100*e:.1f}%)" for s, e in zip(d.scale, d.ECE)], fontsize=6)
    ax.minorticks_off(); ax.set_xlabel("Logit scale s (ECE %)", fontsize=7)
    ax.set_title(arch.capitalize(), fontsize=9); ax.grid(alpha=0.3); ax.legend(fontsize=6)
axs[0].set_ylabel("Median tracking error (m)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig6_ece_sweep.png", dpi=300)
print("wrote figures/fig6_ece_sweep.png")
