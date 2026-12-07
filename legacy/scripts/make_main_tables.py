"""Builds Tables 3, 4, 6 and the equal-resource table from results/raw/main.csv.
All intervals are 95% CIs across runs; 'paired' columns use per-run differences
against the age-based baseline of the same architecture, Pd and run."""
import numpy as np, pandas as pd
from _paths import RAW, TAB
import crn_sim as S

df = pd.read_csv(f"{RAW}/main.csv")

def summarize(metric, ref="base"):
    out = []
    for (a, pdv), g in df.groupby(["arch", "Pd"]):
        b = g[g.treatment == ref].set_index("run")[metric]
        for tr, h in g.groupby("treatment"):
            x = h.set_index("run")[metric]
            m, ci = S.mean_ci(x)
            row = {"arch": a, "Pd": pdv, "treatment": tr, "mean": m, "ci": ci}
            if tr != ref:
                dm, dci = S.mean_ci((b - x).loc[x.index])
                row.update({"paired_reduction": dm, "paired_ci": dci,
                            "reduction_%": (100 * (b.mean() - m) / b.mean()) if b.mean() else np.nan})
            out.append(row)
    return pd.DataFrame(out)

for metric, name in (("mean_util", "table3_utilization"),
                     ("median_err", "table4_tracking_error"),
                     ("p_err_le_5m", "table4_p_err_le_5m"),
                     ("aoi_ss", "table6_aoi"),
                     ("mean_gain_db_per_cpi", "sensing_budget")):
    t = summarize(metric)
    t.to_csv(f"{TAB}/{name}.csv", index=False)
    print(f"\n== {name} ==\n" + t.round(3).to_string(index=False))

# Equal-resource comparison: PA Closed-loop vs age-based + same feedback
er = []
for (a, pdv), g in df.groupby(["arch", "Pd"]):
    fb = g[g.treatment == "base_fb"].set_index("run")["median_err"]
    cl = g[g.treatment == "pa_closed"].set_index("run")["median_err"]
    dm, dci = S.mean_ci(fb - cl)
    er.append({"arch": a, "Pd": pdv, "base_fb": fb.mean(), "pa_closed": cl.mean(),
               "paired_diff_m": dm, "paired_ci_m": dci,
               "runs_closed_better": int((cl < fb).sum()), "n_runs": len(cl)})
er = pd.DataFrame(er)
er.to_csv(f"{TAB}/equal_resource.csv", index=False)
print("\n== equal_resource ==\n" + er.round(3).to_string(index=False))
