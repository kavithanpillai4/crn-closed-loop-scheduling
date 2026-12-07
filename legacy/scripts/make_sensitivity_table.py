import numpy as np, pandas as pd
from _paths import RAW, TAB
import crn_sim as S

df = pd.read_csv(f"{RAW}/sensitivity.csv")
out = []
for (par, v, a), g in df.groupby(["param", "value", "arch"], sort=False):
    row = {"param": par, "value": v, "arch": a}
    for tr, h in g.groupby("treatment"):
        row[tr] = h.median_err.mean()
    cl = g[g.treatment == "pa_closed"].set_index("run").median_err
    fb = g[g.treatment == "base_fb"].set_index("run").median_err
    dm, dci = S.mean_ci(fb - cl)
    row.update({"fb_minus_cl": dm, "fb_minus_cl_ci": dci, "cl_wins": int((fb > cl).sum())})
    if "base" in row:
        b = g[g.treatment == "base"].set_index("run").median_err
        row["cl_reduction_%"] = 100 * (b.mean() - cl.mean()) / b.mean()
        row["feedback_share_%"] = 100 * (b.mean() - fb.mean()) / (b.mean() - cl.mean())
    out.append(row)
t = pd.DataFrame(out)
cols = ["param", "value", "arch", "base", "pa_open", "base_fb", "pa_closed",
        "cl_reduction_%", "feedback_share_%", "fb_minus_cl", "fb_minus_cl_ci", "cl_wins"]
t = t[[c for c in cols if c in t]]
t.to_csv(f"{TAB}/sensitivity.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))
