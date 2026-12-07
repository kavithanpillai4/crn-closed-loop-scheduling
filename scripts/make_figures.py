# =============================================================================
# make_figures.py -- regenerates Figs. 2-6 of the revised paper (IEEE Access style:
# Times-style serif, 8 pt text, 600 dpi). Works inside the repository or standalone.
# Run in Kaggle/Colab (CPU is enough, ~10 min) or locally:  python make_figures.py
# Needs numpy and matplotlib only.
# =============================================================================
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
    folder = folder or os.path.join(REPO_ROOT, "conf_outputs", "main")
    return KappaBank(np.load(os.path.join(folder, which)),
                     np.load(os.path.join(folder, "y_test.npy")), scale)


# =============================================================================
# FIGURES 2-6 (leak-free, observation-level confidence)
# Inputs, anywhere under the working folder or /kaggle/input:
#   obs_bank.npz, kappa_test.npy, y_test.npy   (from the Kaggle training run)
# Outputs: fig2_utilization.png ... fig6_ece_sweep.png in ./figures/
# =============================================================================
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# ---- IEEE Access figure style: Times New Roman, 8 pt everywhere, 600 dpi ----
from matplotlib import font_manager as _fm
_serif = [f for f in ("Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "STIXGeneral")
          if any(f == x.name for x in _fm.fontManager.ttflist)] or ["serif"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": _serif, "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "legend.frameon": True, "legend.framealpha": 0.9, "axes.linewidth": 0.6,
    "lines.linewidth": 1.0, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TITLES = {"centralized": "(a) Centralized", "distributed": "(b) Distributed"}

N_RUNS = int(os.environ.get("N_RUNS", "20"))
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
OUT = os.path.join(_REPO, "figures") if os.path.isdir(os.path.join(_REPO, "conf_outputs")) else "figures"
os.makedirs(OUT, exist_ok=True)

def find(name):
    for root in (os.path.join(_REPO, "conf_outputs", "seed1234"), ".", "/kaggle/input", "/kaggle/working", "/content"):
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not found; upload it next to this script")

OB_PATH = find("obs_bank.npz")
k_test = np.load(find("kappa_test.npy")).ravel()
y_test = np.load(find("y_test.npy")).ravel()
print("Using", OB_PATH)
bank = KappaBank(k_test, y_test)              # only consumes its random stream here
OB = ObservationBank(OB_PATH)

def run(cfg, arch, tr, r, ob_=None, **kw):
    return run_one(cfg, arch, tr, bank, r, kappa_mode="observation", obs_bank=ob_ or OB, **kw)

LAB = {"base": "Age-based", "pa_open": "PA Open-loop", "pa_closed": "PA Closed-loop"}
ARCHS = ("centralized", "distributed")

# ---- collect traces once (Figs. 2, 3, 5) -----------------------------------
traces = {}
for Pd in (1.0, 0.9):
    for arch in ARCHS:
        for tr in ("base", "pa_open", "pa_closed"):
            traces[(Pd, arch, tr)] = [run(Config(Pd=Pd), arch, tr, r, trace=True) for r in range(N_RUNS)]
print("traces done")
t = np.arange(300) * 0.1

# ---- Fig. 2: delivered reports per CPI ---------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
for ax, arch in zip(axs, ARCHS):
    for tr in ("base", "pa_open", "pa_closed"):
        u = np.mean([o["util_series"][:300] for o in traces[(1.0, arch, tr)]], 0)
        ax.plot(t[9:], np.convolve(u, np.ones(10) / 10, mode="valid"), lw=1, label=LAB[tr])  # trailing 1-s moving average
    ax.axhline(2, c="k", ls=":", lw=0.8); ax.set_ylim(0, 2.2)
    ax.set_xlabel("Time (s)"); ax.set_title(TITLES[arch]); ax.grid(alpha=0.3)
axs[0].set_ylabel("Delivered reports per CPI"); axs[1].legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_utilization.png"); plt.close()

# ---- Fig. 3: error CDF -------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.1), sharey=True)
for ax, arch in zip(axs, ARCHS):
    for tr, c in (("base", "C0"), ("pa_open", "C1"), ("pa_closed", "C2")):
        for Pd, ls in ((1.0, "-"), (0.9, "--")):
            e = np.sort(np.concatenate([o["err_samples"] for o in traces[(Pd, arch, tr)]]))
            ax.plot(e, np.arange(1, e.size + 1) / e.size, ls, c=c, lw=1, label=f"{LAB[tr]}, $P_d$ = {Pd}")
    ax.set_xscale("log"); ax.set_xlabel("Tracking error (m)"); ax.set_title(TITLES[arch])
    ax.grid(alpha=0.3, which="both")
axs[0].set_ylabel("Empirical CDF")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.17, 1, 1)); plt.savefig(f"{OUT}/fig3_error_cdf.png"); plt.close()

# ---- Fig. 5: mean AoI over time ------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
for ax, arch in zip(axs, ARCHS):
    for tr in ("base", "pa_open", "pa_closed"):
        ax.plot(t, np.mean([o["aoi_series"][:300] for o in traces[(1.0, arch, tr)]], 0), lw=1, label=LAB[tr])
    ax.set_xlabel("Time (s)"); ax.set_title(TITLES[arch]); ax.grid(alpha=0.3)
axs[0].set_ylabel("Mean AoI (s)"); axs[0].legend(loc="upper left")
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_aoi.png"); plt.close()
print("Figs 2, 3, 5 done")

# ---- Fig. 4: capacity x node density ---------------------------------------
res = {}
for C in (1, 2, 3, 4):
    for ln in (0.1, 0.2, 0.5):
        for arch in ARCHS:
            for tr in ("base", "pa_closed"):
                res[(C, ln, arch, tr)] = np.mean([run(Config(C=C, lambda_n=ln), arch, tr, r)["median_err"]
                                                  for r in range(N_RUNS)])
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.1), sharey=True)
for ax, arch in zip(axs, ARCHS):
    for ln, mk in ((0.1, "o"), (0.2, "s"), (0.5, "^")):
        Cs = [1, 2, 3, 4]
        ax.plot(Cs, [res[(C, ln, arch, "base")] for C in Cs], mk + ":", ms=3.5, lw=0.9, label=f"Age-based, $\\lambda_n$ = {ln}")
        ax.plot(Cs, [res[(C, ln, arch, "pa_closed")] for C in Cs], mk + "-", ms=3.5, lw=1.2, label=f"PA Closed-loop, $\\lambda_n$ = {ln}")
    ax.set_yscale("log"); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("Uplink capacity $C$")
    ax.set_title(TITLES[arch]); ax.grid(alpha=0.3, which="both")
axs[0].set_ylabel("Median tracking error (m)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.17, 1, 1)); plt.savefig(f"{OUT}/fig4_capacity_density.png"); plt.close()
print("Fig 4 done")

# ---- Fig. 6: fixed-AUC re-tempering ------------------------------------------
SCALES = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
XPOS = list(range(len(SCALES)))   # equally spaced positions keep the 8-pt labels apart
ECEs = {sc: KappaBank(k_test, y_test, sc).metrics()["ECE"] for sc in SCALES}
def stats(cfg, arch, tr, ob_=None):
    x = [run(cfg, arch, tr, r, ob_=ob_)["median_err"] for r in range(N_RUNS)]
    return mean_ci(x)
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.3))
for ax, arch in zip(axs, ARCHS):
    for tr, mk, lab in (("pa_open", "o--", "PA Open-loop"), ("pa_closed", "s-", "PA Closed-loop")):
        m = [stats(Config(), arch, tr, ObservationBank(OB_PATH, scale=sc)) for sc in SCALES]
        ax.errorbar(XPOS, [a for a, _ in m], yerr=[b for _, b in m], fmt=mk, ms=3, lw=1, capsize=2, label=lab)
    for tr, ls, lab in (("shuffled", ":", "Shuffled, open loop"), ("shuffled_fb", "-.", "Shuffled, closed loop")):
        ax.axhline(stats(Config(), arch, tr)[0], c="gray", ls=ls, lw=0.8, label=lab)
    ax.axvline(XPOS[SCALES.index(1.0)], c="k", lw=0.6, ls="--"); ax.set_xticks(XPOS)
    ax.set_xticklabels([f"{s:g}\n({100*ECEs[s]:.1f}%)" for s in SCALES])
    ax.minorticks_off(); ax.set_xlabel("Logit scale $s$ (ECE %)")
    ax.set_title(TITLES[arch]); ax.grid(alpha=0.3)
axs[0].set_ylabel("Median tracking error (m)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(f"{OUT}/fig6_ece_sweep.png"); plt.close()
print("All figures saved in", os.path.abspath(OUT))
