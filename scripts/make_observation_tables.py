import pandas as pd
from math import comb
from _paths import RAW, TAB
import crn_sim as S

df = pd.read_csv(f"{RAW}/observation.csv")
out = []
for (mdl, a, pdv), g in df.groupby(["model", "arch", "Pd"], sort=False):
    cl = g[g.condition == "pa_closed"].set_index("run").median_err
    b = g[g.condition == "base"].set_index("run").median_err
    for cond, h in g.groupby("condition", sort=False):
        x = h.set_index("run").median_err
        m, ci = S.mean_ci(x)
        row = {"model": mdl, "arch": a, "Pd": pdv, "condition": cond, "median_err": m, "ci": ci,
               "reduction_vs_base_%": 100 * (b.mean() - m) / b.mean(),
               "util": h.mean_util.mean(), "aoi_ss": h.aoi_ss.mean()}
        row["p_le"] = h["p_err_le_5m"].mean() if mdl == "surrogate" else h["p_err_le_10m"].mean()
        if cond != "pa_closed":
            d = x - cl; dm, dci = S.mean_ci(d); w = int((d > 0).sum()); n = len(d)
            p = min(1.0, 2 * sum(comb(n, k) for k in range(max(w, n - w), n + 1)) / 2 ** n)
            row.update({"minus_paCL": dm, "minus_paCL_ci": dci, "paCL_better_runs": w, "sign_p": p})
        out.append(row)
t = pd.DataFrame(out); t.to_csv(f"{TAB}/observation.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(t.round(3).to_string(index=False))
