"""Leak-free: CNN-only vs LSTM-only vs fused confidence, open and closed loop;
distributed threshold tuned separately for each source (Reviewer 2 Comment 5)."""
import numpy as np, pandas as pd
from math import comb
from _paths import RAW, TAB, N_RUNS
import crn_sim as S
from setup_obs import run, obs

SRC = {"fused": obs("kappa_fused"), "cnn": obs("kappa_cnn"), "lstm": obs("kappa_lstm")}
rows = []
for name, ob_ in SRC.items():
    for arch in ("centralized", "distributed"):
        scales = (0.75,) if arch == "centralized" else (0.25, 0.5, 0.75, 1.0, 1.25)
        for ts in scales:
            cfg = S.Config(thresh_scale=ts)
            for tr in ("pa_open", "pa_closed"):
                for r in range(N_RUNS):
                    rows.append({"source": name, "arch": arch, "thresh_scale": ts, "treatment": tr,
                                 "run": r, **run(cfg, arch, tr, r, ob_=ob_)})
    print(name, "done")
raw = pd.DataFrame(rows); raw.to_csv(f"{RAW}/obs_branches.csv", index=False)
g = raw.groupby(["source", "arch", "treatment", "thresh_scale"]).median_err.agg(
    mean="mean", ci=lambda x: S.mean_ci(x)[1]).reset_index()
g.to_csv(f"{TAB}/branches_all_thresholds.csv", index=False)
print(g.round(2).to_string(index=False))
# nominal threshold and best threshold per source
best = []
for (src, a, tr), h in g.groupby(["source", "arch", "treatment"]):
    nom = h[h.thresh_scale == 0.75].iloc[0]; b = h.loc[h["mean"].idxmin()]
    best.append({"source": src, "arch": a, "treatment": tr, "nominal_m": nom["mean"], "nominal_ci": nom.ci,
                 "best_thresh_scale": b.thresh_scale, "best_m": b["mean"], "best_ci": b.ci})
bt = pd.DataFrame(best); bt.to_csv(f"{TAB}/branches_summary.csv", index=False)
print(bt.round(2).to_string(index=False))
# paired CNN-only vs fused at nominal threshold
for a in ("centralized", "distributed"):
    for tr in ("pa_open", "pa_closed"):
        x = raw[(raw.source == "fused") & (raw.arch == a) & (raw.treatment == tr) & (raw.thresh_scale == 0.75)].set_index("run").median_err
        y = raw[(raw.source == "cnn") & (raw.arch == a) & (raw.treatment == tr) & (raw.thresh_scale == 0.75)].set_index("run").median_err
        dm, dci = S.mean_ci(x - y); w = int((x > y).sum())
        print(f"{a} {tr}: fused - cnn = {dm:.3f} ± {dci:.3f} m, cnn better in {w}/20")
