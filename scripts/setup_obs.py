"""Shared set-up for the leak-free (observation-level) experiments."""
from _paths import ROOT
import crn_sim as S

D = f"{ROOT}/conf_outputs/seed1234"
bank = S.load_bank(folder=D)                 # only consumes its random stream in this mode
ob = S.ObservationBank(f"{D}/obs_bank.npz")
G_MATCH = {"centralized": 4.249, "distributed": 5.394}   # from sim_observation.py

def obs(key="kappa_fused", scale=1.0):
    return S.ObservationBank(f"{D}/obs_bank.npz", key=key, scale=scale)

def run(cfg, arch, tr, r, ob_=None, **kw):
    return S.run_one(cfg, arch, tr, bank, r, kappa_mode="observation", obs_bank=ob_ or ob, **kw)
