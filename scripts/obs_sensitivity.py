"""Leak-free: one-at-a-time sensitivity (Table 9)."""
import pandas as pd
from _paths import RAW, TAB, N_RUNS
import crn_sim as S
from setup_obs import run

SWEEPS = {"g_CV": [1.005, 1.03], "g_CT": [1.05, 1.15], "k_upd": [0.25, 0.65],
          "e_floor": [0.1, 0.5, 2.0], "e_max": [25.0, 100.0],
          "sensing_gain_db": [0.0, 2.0, 6.0, 8.0], "eta": [0.3, 0.9], "beta": [0.05, 0.5]}
FB_ONLY = {"sensing_gain_db", "eta", "beta"}
rows = []
settings = [("nominal", None)] + [(p, v) for p, vs in SWEEPS.items() for v in vs]
for par, v in settings:
    cfg = S.Config() if par == "nominal" else S.Config(**{par: v})
    trs = ("base_fb", "pa_closed") if par in FB_ONLY else ("base", "base_fb", "pa_closed")
    for arch in ("centralized", "distributed"):
        for tr in trs:
            for r in range(N_RUNS):
                rows.append({"param": par, "value": v, "arch": arch, "treatment": tr, "run": r,
                             **run(cfg, arch, tr, r)})
raw = pd.DataFrame(rows); raw.to_csv(f"{RAW}/obs_sensitivity.csv", index=False)
out = []
for (par, v, a), g in raw.groupby(["param", "value", "arch"], sort=False, dropna=False):
    row = {"param": par, "value": v, "arch": a}
    for tr, h in g.groupby("treatment"):
        row[tr] = h.median_err.mean()
    cl = g[g.treatment == "pa_closed"].set_index("run").median_err
    fb = g[g.treatment == "base_fb"].set_index("run").median_err
    row["cl_wins_vs_fb"] = int((fb > cl).sum())
    out.append(row)
t = pd.DataFrame(out); t.to_csv(f"{TAB}/table9_obs_sensitivity.csv", index=False)
pd.set_option("display.width", 200)
print(t.round(2).to_string(index=False))
