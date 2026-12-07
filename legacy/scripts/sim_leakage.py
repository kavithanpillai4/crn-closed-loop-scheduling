"""Review, Reviewer 2 Comment 2: does the scheduler profit from information
about the realized update outcome?  The confidence is generated three ways:
'conditioned' (original surrogate: drawn given this CPI's detection outcome),
'independent' (drawn given an independent outcome with the same detection
probability) and 'snr_estimate' (detection probability of a noisy SNR
estimate, sigma = 2.7 dB, which reproduces the classifier's AUC of ~0.78 on
the dataset's label model)."""
import pandas as pd
from _paths import RAW, N_RUNS
import crn_sim as S

G_MATCH = {"centralized": 4.416, "distributed": 5.229}
bank = S.load_bank()
rows = []
for Pd in (1.0,):
    for arch in ("centralized", "distributed"):
        conds = [("base", "base", "conditioned", 4.0), ("base_fb_matched", "base_fb", "conditioned", G_MATCH[arch]),
                 ("pd_open", "pd_open", "conditioned", 4.0), ("pd_closed", "pd_closed", "conditioned", 4.0)]
        for mode in ("conditioned", "independent", "snr_estimate"):
            conds += [(f"pa_open[{mode}]", "pa_open", mode, 4.0), (f"pa_closed[{mode}]", "pa_closed", mode, 4.0)]
        for name, tr, mode, G in conds:
            cfg = S.Config(Pd=Pd, sensing_gain_db=G)
            for r in range(N_RUNS):
                rows.append({"arch": arch, "Pd": Pd, "condition": name, "run": r,
                             **S.run_one(cfg, arch, tr, bank, r, kappa_mode=mode)})
        print(arch, "done")
pd.DataFrame(rows).to_csv(f"{RAW}/leakage.csv", index=False)
