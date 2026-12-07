"""
crn_sim.py -- scheduling-layer simulator for perception-aware closed-loop
scheduling in cognitive radar networks.

This is the rebuilt simulator that produces every result in Section VI of the
paper. The logic of the original Colab version is unchanged; this file only
adds (i) the equal-resource control conditions requested in review, (ii) an
optional trace used by the provenance tests, and (iii) an optional seed key so
that two conditions can share the contention random stream.

Treatments
----------
base / removed : age-only priority (kappa = 1), no sensing feedback
pa_open        : priority kappa * age, kappa drawn from the classifier outputs
pa_closed      : pa_open + sensing feedback of Eq. (13)
shuffled       : pa_open with kappa assigned to randomly permuted targets
base_fb        : age-only priority + the same sensing feedback as pa_closed
                 (equal-resource control)
shuffled_fb    : shuffled + sensing feedback (closed-loop discrimination ablation)
pd_open        : conventional detection-probability scheduling: priority
                 Pd(SNR) * age, with Pd computed from the target's mean SNR
                 (no classifier, no feedback)
pd_closed      : pd_open with the sensing feedback of Eq. (13); the priority
                 uses Pd at the adapted SNR (SNR-based closed loop, cf. [43])
"""
import hashlib
import os
from dataclasses import dataclass

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FB_TREATMENTS = ("pa_closed", "base_fb", "shuffled_fb", "pd_closed")
PD_BASED = ("pd_open", "pd_closed")
UNIT_KAPPA = ("base", "removed", "base_fb")
SHUFFLED = ("shuffled", "shuffled_fb")


def stable_hash(obj, mod=1_000_000):
    return int(hashlib.md5(repr(obj).encode()).hexdigest(), 16) % mod


@dataclass
class Config:
    K: int = 1800
    cpi_s: float = 0.1
    M: int = 12
    C: int = 2
    Pd: float = 1.0
    use_coverage: bool = True
    region_km: float = 10.0
    lambda_n: float = 0.5
    cov_radius_km: float = 3.0
    speed_kmh: tuple = (20.0, 80.0)
    snr_lo: float = 0.0
    snr_hi: float = 10.0
    knee_db: float = 6.0
    slope_db: float = 1.5
    pd_floor: float = 0.15
    pd_ceil: float = 0.98
    P_stay_CV: float = 0.88
    P_stay_CT: float = 0.62
    g_CV: float = 1.015
    g_CT: float = 1.09
    e0: float = 8.0
    e_floor: float = 1.0
    e_max: float = 50.0
    k_upd: float = 0.45
    eta: float = 0.65
    beta: float = 0.20
    kappa_min: float = 0.15
    kappa_max: float = 0.95
    sensing_gain_db: float = 4.0
    ema_alpha: float = None
    thresh_scale: float = 0.75
    coll_per_excess: float = 0.08
    coll_max: float = 0.5

    @property
    def thresh(self):
        return self.thresh_scale * self.M / self.C


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class KappaBank:
    """Held-out classifier outputs, sampled conditioned on the true label.
    `scale` re-tempers the logits: AUC unchanged, ECE changes."""

    def __init__(self, kappa, y, scale=1.0):
        kappa = np.asarray(kappa, float).ravel()
        y = np.asarray(y).ravel().astype(int)
        if scale != 1.0:
            kappa = 1.0 / (1.0 + np.exp(-scale * _logit(kappa)))
        self.kappa, self.y = kappa, y
        self.pos, self.neg = kappa[y == 1], kappa[y == 0]

    def sample(self, d, rng):
        out = np.empty(d.size)
        npos = int(d.sum())
        out[d] = self.pos[rng.integers(0, self.pos.size, npos)]
        out[~d] = self.neg[rng.integers(0, self.neg.size, d.size - npos)]
        return out

    def metrics(self):
        return {"ECE": ece(self.kappa, self.y), "AUC": auc(self.kappa, self.y)}


class ObservationBank:
    """Classifier outputs on freshly generated observations at fixed SNRs
    (training/observation_bank.py). sample(snr_db) returns, for each target,
    the classifier's output on a new record at the nearest grid SNR. The
    output never depends on the detection outcome."""

    def __init__(self, path=None, key="kappa_fused", scale=1.0):
        path = path or os.path.join(REPO_ROOT, "conf_outputs", "seed1234", "obs_bank.npz")
        z = np.load(path)
        self.grid = z["snr_grid"].astype(float)
        k = z[key].astype(float)
        if scale != 1.0:   # re-tempering, same transform as KappaBank
            k = 1.0 / (1.0 + np.exp(-scale * _logit(k)))
        self.k = k

    def sample(self, snr_db, rng):
        b = np.clip(np.rint((np.asarray(snr_db) - self.grid[0]) / (self.grid[1] - self.grid[0])).astype(int),
                    0, len(self.grid) - 1)
        return self.k[b, rng.integers(0, self.k.shape[1], b.size)]


def ece(p, y, n_bins=15):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y).astype(int)
    ranks = np.empty(len(p))
    ranks[np.argsort(p)] = np.arange(1, len(p) + 1)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, ranks) / cnt)[inv]
    n1, n0 = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def apply_track_updates(err, age, sel, success, cfg):
    """Track-error and age update for the selected reports.
    Deliberately takes no confidence input: the update is identical for every
    scheduling condition (checked by tests/test_provenance.py)."""
    for m in sel:
        if success[m]:
            err[m] = max(cfg.e_floor, (1 - cfg.k_upd) * err[m])
            age[m] = 0
    return err, age


def run_one(cfg, arch, treatment, bank, run_idx, base_seed=2026,
            seed_key=None, trace=False, kappa_mode="conditioned", snr_noise_db=2.7,
            obs_bank=None):
    """kappa_mode (review, Reviewer 2 Comment 2):
    conditioned  -- kappa drawn from the outputs whose label equals this CPI's
                    detection outcome d (the original surrogate)
    independent  -- kappa drawn from the outputs whose label equals an
                    independent draw d' ~ Pd(SNR_eff): carries the same SNR
                    information but nothing about the realized outcome d
    snr_estimate -- kappa = Pd(SNR_eff + e), e ~ N(0, snr_noise_db^2): a
                    noisy SNR-based detection-probability estimate
    observation  -- kappa = trained classifier's output on a freshly
                    generated observation at the target's effective SNR
                    (obs_bank); independent of d given the SNR
    """
    key = treatment if seed_key is None else seed_key
    w = np.random.default_rng(base_seed + 1000 * run_idx)        # world: shared by all conditions
    c = np.random.default_rng(base_seed + 1000 * run_idx + 7)    # confidence sampling
    s = np.random.default_rng(base_seed + 1000 * run_idx + 13 +  # contention
                              stable_hash((arch, key), 997))
    x = np.random.default_rng(base_seed + 1000 * run_idx + 41)   # non-leaky confidence draws
    fb = treatment in FB_TREATMENTS
    M, C, K = cfg.M, cfg.C, cfg.K
    snr = w.uniform(cfg.snr_lo, cfg.snr_hi, M)
    pd_true = np.clip(1 / (1 + np.exp(-(snr - cfg.knee_db) / cfg.slope_db)),
                      cfg.pd_floor, cfg.pd_ceil)
    perm = w.permutation(M)
    n_nodes = max(1, w.poisson(cfg.lambda_n * cfg.region_km ** 2))
    nodes = w.uniform(0, cfg.region_km, (n_nodes, 2))
    pos = w.uniform(0, cfg.region_km, (M, 2))
    spd = w.uniform(*cfg.speed_kmh, M) / 3600.0
    hd = w.uniform(0, 2 * np.pi, M)
    vel = np.stack([spd * np.cos(hd), spd * np.sin(hd)], 1)
    mode = w.integers(0, 2, M)
    err = np.full(M, cfg.e0)
    age = np.zeros(M)
    psi = np.full(M, cfg.kappa_min)
    err_samples = np.empty(K * M)
    aoi = np.empty(K)
    util = np.empty(K)
    cov = np.empty(K)
    gain_used = np.zeros(K)
    kappas_seen = [] if trace else None
    sel_kappa, sel_d = ([], []) if trace else (None, None)
    kap_ema = None

    for k in range(K):
        u = w.random(M)
        mode = np.where(mode == 0, (u > cfg.P_stay_CV).astype(int),
                        (u <= cfg.P_stay_CT).astype(int))
        u_d = w.random(M)
        if fb:  # Eq. (13) state -> better sensing at this CPI
            gain = cfg.sensing_gain_db * (psi - cfg.kappa_min) / (cfg.kappa_max - cfg.kappa_min)
            pd_eff = np.clip(1 / (1 + np.exp(-(snr + gain - cfg.knee_db) / cfg.slope_db)),
                             cfg.pd_floor, cfg.pd_ceil)
            gain_used[k] = gain.sum()
        else:
            gain = 0.0
            pd_eff = pd_true
        d = u_d < pd_eff
        hit = w.random(M) < cfg.Pd
        pos += vel * cfg.cpi_s
        for dim in (0, 1):
            lo, hi = pos[:, dim] < 0, pos[:, dim] > cfg.region_km
            pos[lo, dim] *= -1
            pos[hi, dim] = 2 * cfg.region_km - pos[hi, dim]
            vel[lo | hi, dim] *= -1
        covered = (np.linalg.norm(nodes[:, None, :] - pos[None, :, :], axis=-1)
                   <= cfg.cov_radius_km).any(0)
        cov[k] = covered.mean()
        err = np.minimum(err * np.where(mode == 1, cfg.g_CT, cfg.g_CV), cfg.e_max)
        age += 1
        if kappa_mode == "conditioned":
            d_k = d
        elif kappa_mode == "independent":
            d_k = x.random(M) < pd_eff
        else:
            d_k = d
        fresh = bank.sample(d_k[perm] if treatment in SHUFFLED else d_k, c)
        if kappa_mode == "observation":
            fresh = obs_bank.sample(snr + (gain if fb else 0.0), x)
            if treatment in SHUFFLED:
                fresh = fresh[perm]
        if kappa_mode == "snr_estimate":
            est = snr + (gain if fb else 0.0) + x.normal(0.0, snr_noise_db, M)
            fresh = 1 / (1 + np.exp(-(est - cfg.knee_db) / cfg.slope_db))
            if treatment in SHUFFLED:
                fresh = fresh[perm]
        if treatment in UNIT_KAPPA:
            kap = np.ones(M)
        elif treatment in PD_BASED:
            kap = pd_eff.copy()
        else:
            kap = fresh
        if cfg.ema_alpha is not None and treatment not in UNIT_KAPPA + PD_BASED:
            kap_ema = kap.copy() if kap_ema is None else cfg.ema_alpha * kap + (1 - cfg.ema_alpha) * kap_ema
            kap = kap_ema
        if trace and treatment not in UNIT_KAPPA + PD_BASED:
            kappas_seen.append(kap.copy())
        score = np.where(covered, kap * age, -np.inf)
        if arch == "centralized":
            cand = np.where(np.isfinite(score))[0]
            sel = cand[np.argsort(score[cand])[-C:]] if cand.size else np.array([], int)
        else:
            cand = np.where(score >= cfg.thresh)[0]
            if cand.size == 0:
                sel = np.array([], int)
            else:
                p_col = min(cfg.coll_per_excess * max(0, cand.size - C), cfg.coll_max)
                n_ok = int(s.binomial(min(C, cand.size), 1 - p_col))
                sel = s.choice(cand, n_ok, replace=False) if n_ok else np.array([], int)
        util[k] = sel.size
        if trace:
            sel_kappa.append(kap[sel]); sel_d.append(d[sel])
        err, age = apply_track_updates(err, age, sel, d & hit, cfg)
        if fb:
            was = np.zeros(M, bool)
            was[sel] = True
            psi = np.where(was, psi + cfg.eta * (cfg.kappa_max - psi),
                           psi - cfg.beta * (psi - cfg.kappa_min))
        err_samples[k * M:(k + 1) * M] = err
        aoi[k] = age.mean() * cfg.cpi_s

    out = {"median_err": float(np.median(err_samples)),
           "p_err_le_5m": float((err_samples <= 5.0).mean()),
           "mean_util": float(util.mean()),
           "aoi_ss": float(aoi[int(0.75 * K):].mean()),
           "coverage": float(cov.mean()),
           "mean_gain_db_per_cpi": float(gain_used.mean())}
    if trace:
        out["kappas_seen"] = np.concatenate(kappas_seen) if kappas_seen else np.array([])
        out["err_samples"] = err_samples
        out["aoi_series"] = aoi
        out["util_series"] = util
        out["sel_kappa"] = np.concatenate(sel_kappa) if sel_kappa else np.array([])
        out["sel_d"] = np.concatenate(sel_d) if sel_d else np.array([], bool)
    return out


def mean_ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def load_bank(scale=1.0, folder=None, which="kappa_test.npy"):
    folder = folder or os.path.join(REPO_ROOT, "conf_outputs", "seed1234")
    return KappaBank(np.load(os.path.join(folder, which)),
                     np.load(os.path.join(folder, "y_test.npy")), scale)
