"""Writes every leak-free table of the revised paper as highlighted LaTeX."""
import numpy as np, pandas as pd
from _paths import RAW, TAB, ROOT
import crn_sim as S

H = lambda s: r"\hl{" + str(s) + "}"
def row(*cells): return " & ".join(cells) + r" \\"
D = f"{ROOT}/conf_outputs/seed1234"; L = []

# ---- Table 2 ----
y = np.load(f"{D}/y_test.npy").ravel()
z = np.load(f"{D}/obs_bank.npz")
Tc, Tl, Tf = float(z["T_cnn"]), float(z["T_lstm"]), float(z["T_fused"])
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
sig = lambda x: 1 / (1 + np.exp(-x))
kc, kl, kf = [np.load(f"{D}/{n}.npy").ravel() for n in ("kappa_cnn_test", "kappa_lstm_test", "kappa_test")]
def met(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return S.auc(p, y), 100 * S.ece(p, y), -np.mean(y*np.log(p)+(1-y)*np.log(1-p)), np.mean((p-y)**2)
rows2 = [("CNN (raw, $T=1$)", sig(Tc*lg(kc))), (f"CNN (calibrated, $T={Tc:.3f}$)", kc),
         ("LSTM (raw, $T=1$)", sig(Tl*lg(kl))), (f"LSTM (calibrated, $T={Tl:.3f}$)", kl),
         ("Fused (raw, $T=1$)", sig(Tf*lg(kf))), (f"Fused (calibrated, $T={Tf:.3f}$)", kf)]
L += [r"% ===== TABLE 2 (replace body) =====", r"Model & AUC & ECE (\%) & NLL & Brier \\ \hline"]
for name, p in rows2:
    a, e, n, b = met(p); L.append(row(H(name), H(f"{a:.4f}"), H(f"{e:.2f}"), H(f"{n:.4f}"), H(f"{b:.4f}")))

# ---- Tables 3, 4, 6 and 10 from observation.csv ----
ob = pd.read_csv(f"{RAW}/observation.csv")
NAMES = {"centralized": {"base": "AoI-based", "pa_open": "PA Open-loop", "pa_closed": "PA Closed-loop",
                         "base_fb_matched": "AoI+FB", "pd_open": "SNR-based OL", "pd_closed": "SNR-based CL"},
         "distributed": {"base": "AoII-based", "pa_open": "PA Open-loop", "pa_closed": "PA Closed-loop",
                         "base_fb_matched": "AoII+FB", "pd_open": "SNR-based OL", "pd_closed": "SNR-based CL"}}
ORDER = ["base", "pa_open", "pa_closed", "base_fb_matched", "pd_open", "pd_closed"]
def block(model, metric, fmt, pds=(1.0, 0.9), extra=None, conds=ORDER):
    out = []
    for arch in ("centralized", "distributed"):
        first = True
        for c in conds:
            for pdv in pds:
                g = ob[(ob.model == model) & (ob.arch == arch) & (ob.condition == c) & (ob.Pd == pdv)]
                m, ci = S.mean_ci(g[metric])
                cells = [H(arch.capitalize()) if first else "", H(NAMES[arch][c])]
                if len(pds) > 1: cells.append(H(f"{pdv}"))
                cells.append(H(fmt.format(m, ci)))
                if extra: cells.append(H(f"{g[extra].mean():.3f}"))
                out.append(row(*cells)); first = False
        out.append(r"\hline")
    return out
L += ["", r"% ===== TABLE 3: utilized capacity (Pd = 1.0) ====="]
L += block("surrogate", "mean_util", "{:.3f} $\\pm$ {:.3f}", pds=(1.0,), conds=["base", "pa_open", "pa_closed"])
L += ["", r"% ===== TABLE 4: median tracking error (m), surrogate; last column Pr{err<=5 m} ====="]
L += block("surrogate", "median_err", "{:.3f} $\\pm$ {:.3f}", extra="p_err_le_5m")
L += ["", r"% ===== TABLE 6: steady-state mean AoI (s), Pd = 1.0 ====="]
L += block("surrogate", "aoi_ss", "{:.3f} $\\pm$ {:.3f}", pds=(1.0,), conds=["base", "pa_open", "pa_closed"])
L += ["", r"% ===== TABLE 10: Kalman filter, median error (m); last column Pr{err<=10 m} ====="]
L += block("kalman", "median_err", "{:.2f} $\\pm$ {:.2f}", extra="p_err_le_10m")

# ---- Table 5 ----
t5 = pd.read_csv(f"{TAB}/table5_capacity_density_load.csv")
L += ["", r"% ===== TABLE 5: reduction (%) by PA Closed-loop vs age-based; cent / dist ====="]
for C in (1, 2, 3, 4):
    cells = [H(f"$C={C}$")]
    for ln in (0.1, 0.2, 0.5):
        for a in ("centralized", "distributed"):
            cells.append(H(f"{t5[(t5.C==C)&(t5.lambda_n==ln)&(t5.M==12)&(t5.arch==a)]['gain_%'].iloc[0]:.1f}"))
    L.append(row(*cells))

# ---- Table 7 ----
t7 = pd.read_csv(f"{TAB}/table7_fig6_obs.csv"); br = pd.read_csv(f"{TAB}/branches_all_thresholds.csv")
def g7(a, tr):
    r = t7[(t7.arch == a) & (t7.treatment == tr) & (t7.scale == 1.0)].iloc[0]; return f"{r.median_err:.2f} $\\pm$ {r.ci:.2f}"
def gb(src, a, tr):
    r = br[(br.source == src) & (br.arch == a) & (br.treatment == tr) & (br.thresh_scale == 0.75)].iloc[0]
    return f"{r['mean']:.2f} $\\pm$ {r.ci:.2f}"
L += ["", r"% ===== TABLE 7: treatment ablation; columns: cent open | cent closed | dist open | dist closed ====="]
L.append(row(H("Fused (calibrated)"), H(g7("centralized","pa_open")), H(g7("centralized","pa_closed")), H(g7("distributed","pa_open")), H(g7("distributed","pa_closed"))))
L.append(row(H("CNN only"), H(gb("cnn","centralized","pa_open")), H(gb("cnn","centralized","pa_closed")), H(gb("cnn","distributed","pa_open")), H(gb("cnn","distributed","pa_closed"))))
L.append(row(H("LSTM only"), H(gb("lstm","centralized","pa_open")), H(gb("lstm","centralized","pa_closed")), H(gb("lstm","distributed","pa_open")), H(gb("lstm","distributed","pa_closed"))))
L.append(row(H("Shuffled (AUC = 0.5)"), H(g7("centralized","shuffled")), H(g7("centralized","shuffled_fb")), H(g7("distributed","shuffled")), H(g7("distributed","shuffled_fb"))))
def gbase(a):
    g = ob[(ob.model == "surrogate") & (ob.arch == a) & (ob.condition == "base") & (ob.Pd == 1.0)].median_err
    m, ci = S.mean_ci(g); return f"{m:.2f} $\\pm$ {ci:.2f}"
L.append(row(H("Removed ($\\kappa=1$)"), H(gbase("centralized")), H(g7("centralized","base_fb")), H(gbase("distributed")), H(g7("distributed","base_fb"))))

# ---- Table 8 ----
t8 = pd.read_csv(f"{TAB}/table8_scheduled_calibration.csv")
L += ["", r"% ===== TABLE 8: calibration of scheduled reports ====="]
for _, r in t8.iterrows():
    cond = {"-": "--", "pa_open": "PA Open-loop", "pa_closed": "PA Closed-loop"}[r.condition]
    st = {"offline test split": "Offline test split", "centralized": "Centralized", "distributed": "Distributed"}[r.set]
    L.append(row(H(st), H(cond), H(f"{r.positive_rate:.3f}"), H(f"{r['ECE_%']:.2f}"), H(f"{r.AUC:.3f}")))

# ---- Table 9 ----
t9 = pd.read_csv(f"{TAB}/table9_obs_sensitivity.csv")
NM = {"nominal": "Nominal", "g_CV": r"$g_{\mathrm{CV}}$", "g_CT": r"$g_{\mathrm{CT}}$", "k_upd": r"Update factor $k$",
      "e_floor": "Error floor (m)", "e_max": "Error ceiling (m)", "sensing_gain_db": r"Max.\ gain $G$ (dB)",
      "eta": r"$\eta$", "beta": r"$\beta$"}
f = lambda x: "--" if pd.isna(x) else f"{x:.2f}"
L += ["", r"% ===== TABLE 9: sensitivity; columns AoI | FB | PA-CL (cent) | AoII | FB | PA-CL (dist) ====="]
for (par, v), g in t9.groupby(["param", "value"], sort=False, dropna=False):
    c = g[g.arch == "centralized"].iloc[0]; d = g[g.arch == "distributed"].iloc[0]
    lab = NM[par] if par == "nominal" else f"{NM[par]} $=$ {v:g}"
    L.append(row(H(lab), *[H(f(c.get(k))) for k in ("base", "base_fb", "pa_closed")],
                 *[H(f(d.get(k))) for k in ("base", "base_fb", "pa_closed")]))
    if par == "nominal": L.append(r"\hline")
open(f"{ROOT}/results/leak_free_tables.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L))
