import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import RAW, TAB, FIG
import crn_sim as S

raw = pd.read_csv(f"{RAW}/capacity_density.csv")
rows = []
for (C, ln, a), g in raw.groupby(["C", "lambda_n", "arch"]):
    b = g[g.treatment == "base"].set_index("run").median_err
    p = g[g.treatment == "pa_closed"].set_index("run").median_err
    dm, dci = S.mean_ci(b - p)
    rows.append({"C": C, "lambda_n": ln, "arch": a, "base": b.mean(), "pa_closed": p.mean(),
                 "gain_%": 100 * (b.mean() - p.mean()) / b.mean(),
                 "paired_reduction_m": dm, "paired_ci_m": dci})
t = pd.DataFrame(rows); t.to_csv(f"{TAB}/table5_capacity_density.csv", index=False)
print(t.round(2).to_string(index=False))
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True)
for ax, arch in zip(axs, ("centralized", "distributed")):
    for ln, mk in ((0.1, "o"), (0.2, "s"), (0.5, "^")):
        d = t[(t.arch == arch) & (t.lambda_n == ln)]
        ax.plot(d.C, d.base, mk + ":", ms=3, lw=0.8, label=f"Age-based, λn={ln}")
        ax.plot(d.C, d.pa_closed, mk + "-", ms=3, lw=1.2, label=f"PA Closed-loop, λn={ln}")
    ax.set_yscale("log"); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("Uplink capacity C")
    ax.set_title(arch.capitalize()); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=5)
axs[0].set_ylabel("Median tracking error (m)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_capacity_density.png", dpi=300)
print("wrote figures/fig4_capacity_density.png")
