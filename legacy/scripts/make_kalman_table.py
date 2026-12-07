import pandas as pd
from math import comb
from _paths import RAW, TAB
import crn_sim as S

df = pd.read_csv(f"{RAW}/kalman.csv")
out = []
for (a, pdv), g in df.groupby(["arch", "Pd"]):
    cl = g[g.condition == "pa_closed"].set_index("run")
    base = g[g.condition == "base"].set_index("run")
    for cond, h in g.groupby("condition", sort=False):
        h = h.set_index("run")
        row = {"arch": a, "Pd": pdv, "condition": cond}
        for met in ("median_err", "rmse"):
            m, ci = S.mean_ci(h[met]); row[met] = m; row[met + "_ci"] = ci
        row["p_err_le_10m"] = h.p_err_le_10m.mean()
        row["aoi_ss"] = h.aoi_ss.mean()
        row["rmse_red_vs_base_%"] = 100 * (base.rmse.mean() - h.rmse.mean()) / base.rmse.mean()
        if cond != "pa_closed":
            d = h.rmse - cl.rmse; dm, dci = S.mean_ci(d)
            w = int((d > 0).sum()); n = len(d)
            p = min(1.0, 2 * sum(comb(n, k) for k in range(max(w, n - w), n + 1)) / 2 ** n)
            row.update({"rmse_minus_paCL": dm, "ci": dci, "paCL_wins": w, "sign_p": p})
        out.append(row)
t = pd.DataFrame(out); t.to_csv(f"{TAB}/kalman.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(3).to_string(index=False))
