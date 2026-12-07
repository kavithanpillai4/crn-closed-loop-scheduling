import pandas as pd
from math import comb
from _paths import RAW, TAB
import crn_sim as S

df = pd.read_csv(f"{RAW}/pd_baseline.csv")
out = []
for (a, pdv), g in df.groupby(["arch", "Pd"]):
    for tr, h in g.groupby("treatment"):
        m, ci = S.mean_ci(h.median_err)
        out.append({"arch": a, "Pd": pdv, "treatment": tr, "median_err": m, "ci": ci,
                    "p_err_le_5m": h.p_err_le_5m.mean(), "aoi_ss": h.aoi_ss.mean(),
                    "util": h.mean_util.mean()})
    for ref, test in (("pd_open", "pa_open"), ("pd_closed", "pa_closed")):
        x = g[g.treatment == ref].set_index("run").median_err
        y = g[g.treatment == test].set_index("run").median_err
        d = x - y; dm, dci = S.mean_ci(d); w = int((d > 0).sum()); n = len(d)
        p = min(1.0, 2 * sum(comb(n, k) for k in range(max(w, n - w), n + 1)) / 2 ** n)
        out.append({"arch": a, "Pd": pdv, "treatment": f"paired {ref} - {test}",
                    "median_err": dm, "ci": dci, "p_err_le_5m": w, "aoi_ss": p, "util": n})
t = pd.DataFrame(out); t.to_csv(f"{TAB}/pd_baseline.csv", index=False)
pd.set_option("display.width", 200)
print(t.round(4).to_string(index=False))
print("(paired rows: p_err_le_5m = runs where learned confidence wins, aoi_ss = sign-test p, util = n)")
