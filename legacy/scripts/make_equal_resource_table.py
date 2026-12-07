import numpy as np, pandas as pd
from math import comb
from _paths import RAW, TAB
import crn_sim as S

df = pd.read_csv(f"{RAW}/equal_resource.csv")
base = pd.read_csv(f"{RAW}/main.csv")
out = []
for (a, pdv), g in df.groupby(["arch", "Pd"]):
    cl = g[g.condition == "pa_closed"].set_index("run")
    b0 = base[(base.arch == a) & (base.Pd == pdv) & (base.treatment == "base")].set_index("run").median_err
    for cond in ("base_fb", "base_fb_matched"):
        h = g[g.condition == cond].set_index("run")
        diff = h.median_err - cl.median_err
        dm, dci = S.mean_ci(diff)
        wins = int((diff > 0).sum()); n = len(diff)
        p_sign = min(1.0, 2 * sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n)
        out.append({"arch": a, "Pd": pdv, "control": cond, "G_dB": h.G_dB.iloc[0],
                    "budget_control": h.mean_gain_db_per_cpi.mean(),
                    "budget_pa_closed": cl.mean_gain_db_per_cpi.mean(),
                    "age_based_m": b0.mean(), "control_m": h.median_err.mean(),
                    "pa_closed_m": cl.median_err.mean(),
                    "paired_diff_m": dm, "paired_ci_m": dci,
                    "runs_pa_closed_better": wins, "n_runs": n, "sign_test_p": p_sign,
                    "share_of_gain_from_feedback_%":
                        100 * (b0.mean() - h.median_err.mean()) / (b0.mean() - cl.median_err.mean())})
t = pd.DataFrame(out); t.to_csv(f"{TAB}/equal_resource.csv", index=False)
pd.set_option("display.width", 250)
print(t.round(4).to_string(index=False))
