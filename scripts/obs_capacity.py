"""Leak-free: capacity x density grid (Fig. 4, Table 5) and target load."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _paths import RAW, TAB, FIG, N_RUNS
import crn_sim as S
from setup_obs import run

rows = []
grid = [(C, ln, 12) for C in (1, 2, 3, 4) for ln in (0.1, 0.2, 0.5)] + [(2, 0.5, 6), (2, 0.5, 24)]
for C, ln, M in grid:
    cfg = S.Config(C=C, lambda_n=ln, M=M)
    for arch in ("centralized", "distributed"):
        for tr in ("base", "pa_closed"):
            for r in range(N_RUNS):
                rows.append({"C": C, "lambda_n": ln, "M": M, "arch": arch, "treatment": tr, "run": r,
                             **run(cfg, arch, tr, r)})
raw = pd.DataFrame(rows); raw.to_csv(f"{RAW}/obs_capacity.csv", index=False)
out = []
for (C, ln, M, a), g in raw.groupby(["C", "lambda_n", "M", "arch"]):
    b = g[g.treatment == "base"].set_index("run").median_err
    p = g[g.treatment == "pa_closed"].set_index("run").median_err
    dm, dci = S.mean_ci(b - p)
    out.append({"C": C, "lambda_n": ln, "M": M, "arch": a, "base": b.mean(), "pa_closed": p.mean(),
                "gain_%": 100 * (b.mean() - p.mean()) / b.mean(), "paired_red_m": dm, "paired_ci_m": dci,
                "wins": int((b > p).sum()), "coverage": g.coverage.mean()})
t = pd.DataFrame(out); t.to_csv(f"{TAB}/table5_capacity_density_load.csv", index=False)
print(t.round(2).to_string(index=False))
t12 = t[t.M == 12]
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True)
for ax, arch in zip(axs, ("centralized", "distributed")):
    for ln, mk in ((0.1, "o"), (0.2, "s"), (0.5, "^")):
        d = t12[(t12.arch == arch) & (t12.lambda_n == ln)]
        ax.plot(d.C, d.base, mk + ":", ms=3, lw=0.8, label=f"Age-based, λn={ln}")
        ax.plot(d.C, d.pa_closed, mk + "-", ms=3, lw=1.2, label=f"PA Closed-loop, λn={ln}")
    ax.set_yscale("log"); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("Uplink capacity C")
    ax.set_title(arch.capitalize()); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=5)
axs[0].set_ylabel("Median tracking error (m)")
plt.tight_layout(); plt.savefig(f"{FIG}/fig4_capacity_density.png", dpi=300)
