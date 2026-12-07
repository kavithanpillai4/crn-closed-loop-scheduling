"""
crn_kf.py -- validation of the scheduling results with an explicit state
estimator (review, Reviewer 2 Comment 4).

The scheduling layer (priorities, Top-C polling, gated triggering, contention,
sensing feedback, confidence sampling) is identical to crn_sim.py. What changes
is everything below it:

* true target motion: 2-D kinematics with a Markov mode chain; in the
  coordinated-turn (CT) mode the velocity vector rotates at a per-target turn
  rate, in the constant-velocity (CV) mode it does not;
* measurements: a successful report delivers a 2-D position measurement whose
  standard deviation follows the radar range-accuracy relation
  sigma = dR / sqrt(2 * SNR), with range resolution dR = c / (2B), B = 10 MHz,
  evaluated at the report's effective SNR (so extra sensing also improves
  measurement accuracy);
* estimation: the fusion center runs one constant-velocity Kalman filter per
  target, predicting every CPI and updating on each successful report.

Tracking error is the Euclidean distance between the Kalman estimate and the
true position, for every target and CPI.
"""
import numpy as np

from crn_sim import Config, stable_hash, FB_TREATMENTS, UNIT_KAPPA, SHUFFLED, PD_BASED

C_LIGHT = 3e8


def run_one_kf(cfg, arch, treatment, bank, run_idx, base_seed=2026,
               bandwidth_hz=10e6, sigma_a=2.0, turn_deg_s=(2.0, 6.0),
               init_pos_std=50.0, init_vel_std=10.0, kappa_mode="conditioned", obs_bank=None):
    w = np.random.default_rng(base_seed + 1000 * run_idx)        # world (shared)
    c = np.random.default_rng(base_seed + 1000 * run_idx + 7)    # confidence sampling
    s = np.random.default_rng(base_seed + 1000 * run_idx + 13 + stable_hash((arch, treatment), 997))
    z = np.random.default_rng(base_seed + 1000 * run_idx + 29)   # measurement noise, motion (shared)
    xo = np.random.default_rng(base_seed + 1000 * run_idx + 41)  # observation-level confidence draws
    fb = treatment in FB_TREATMENTS
    M, C, K, dt = cfg.M, cfg.C, cfg.K, cfg.cpi_s

    snr = w.uniform(cfg.snr_lo, cfg.snr_hi, M)
    pd_true = np.clip(1 / (1 + np.exp(-(snr - cfg.knee_db) / cfg.slope_db)), cfg.pd_floor, cfg.pd_ceil)
    perm = w.permutation(M)
    n_nodes = max(1, w.poisson(cfg.lambda_n * cfg.region_km ** 2))
    nodes = w.uniform(0, cfg.region_km, (n_nodes, 2)) * 1000.0          # metres
    pos = w.uniform(0, cfg.region_km, (M, 2)) * 1000.0
    spd = w.uniform(*cfg.speed_kmh, M) / 3.6                             # m/s
    hd = w.uniform(0, 2 * np.pi, M)
    vel = np.stack([spd * np.cos(hd), spd * np.sin(hd)], 1)
    mode = w.integers(0, 2, M)
    omega = np.deg2rad(z.uniform(*turn_deg_s, M)) * z.choice([-1.0, 1.0], M)
    L = cfg.region_km * 1000.0
    R_cov = cfg.cov_radius_km * 1000.0
    dR = C_LIGHT / (2 * bandwidth_hz)

    # Kalman filter, CV model, state [x, y, vx, vy]
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    q = sigma_a ** 2
    Q1 = q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
    Q = np.zeros((4, 4)); Q[np.ix_([0, 2], [0, 2])] = Q1; Q[np.ix_([1, 3], [1, 3])] = Q1
    H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0
    xh = np.concatenate([pos + z.normal(0, init_pos_std, (M, 2)),
                         vel + z.normal(0, init_vel_std, (M, 2))], 1)
    P = np.tile(np.diag([init_pos_std**2] * 2 + [init_vel_std**2] * 2), (M, 1, 1))

    age = np.zeros(M)
    psi = np.full(M, cfg.kappa_min)
    errs = np.empty((K, M))
    util = np.empty(K)
    aoi = np.empty(K)

    for k in range(K):
        u = w.random(M)
        mode = np.where(mode == 0, (u > cfg.P_stay_CV).astype(int), (u <= cfg.P_stay_CT).astype(int))
        u_d = w.random(M)
        gain = (cfg.sensing_gain_db * (psi - cfg.kappa_min) / (cfg.kappa_max - cfg.kappa_min)
                if fb else np.zeros(M))
        snr_eff = snr + gain
        pd_eff = np.clip(1 / (1 + np.exp(-(snr_eff - cfg.knee_db) / cfg.slope_db)), cfg.pd_floor, cfg.pd_ceil)
        d = u_d < pd_eff
        hit = w.random(M) < cfg.Pd
        noise = z.standard_normal((M, 2))
        # true motion: rotate velocity in CT mode, move, reflect at boundary
        th = np.where(mode == 1, omega * dt, 0.0)
        cs, sn = np.cos(th), np.sin(th)
        vel = np.stack([cs * vel[:, 0] - sn * vel[:, 1], sn * vel[:, 0] + cs * vel[:, 1]], 1)
        pos = pos + vel * dt
        for dim in (0, 1):
            lo, hi = pos[:, dim] < 0, pos[:, dim] > L
            pos[lo, dim] *= -1
            pos[hi, dim] = 2 * L - pos[hi, dim]
            vel[lo | hi, dim] *= -1
        covered = (np.linalg.norm(nodes[:, None, :] - pos[None, :, :], axis=-1) <= R_cov).any(0)
        # KF prediction for all tracks
        xh = xh @ F.T
        P = F @ P @ F.T + Q
        age += 1
        # scheduling layer, identical to crn_sim.py
        fresh = bank.sample(d[perm] if treatment in SHUFFLED else d, c)
        if kappa_mode == "observation":
            fresh = obs_bank.sample(snr_eff, xo)
            if treatment in SHUFFLED:
                fresh = fresh[perm]
        if treatment in UNIT_KAPPA:
            kap = np.ones(M)
        elif treatment in PD_BASED:
            kap = pd_eff.copy()
        else:
            kap = fresh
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
        # KF update with a position measurement for every successful report
        for m in sel:
            if d[m] and hit[m]:
                sig = dR / np.sqrt(2 * 10 ** (snr_eff[m] / 10))
                zm = pos[m] + sig * noise[m]
                R = np.eye(2) * sig ** 2
                S_ = H @ P[m] @ H.T + R
                Kg = P[m] @ H.T @ np.linalg.inv(S_)
                xh[m] = xh[m] + Kg @ (zm - H @ xh[m])
                P[m] = (np.eye(4) - Kg @ H) @ P[m]
                age[m] = 0
        if fb:
            was = np.zeros(M, bool); was[sel] = True
            psi = np.where(was, psi + cfg.eta * (cfg.kappa_max - psi), psi - cfg.beta * (psi - cfg.kappa_min))
        errs[k] = np.linalg.norm(xh[:, :2] - pos, axis=1)
        aoi[k] = age.mean() * dt

    e = errs.ravel()
    return {"median_err": float(np.median(e)),
            "rmse": float(np.sqrt(np.mean(e ** 2))),
            "p_err_le_10m": float((e <= 10.0).mean()),
            "p95_err": float(np.percentile(e, 95)),
            "mean_util": float(util.mean()),
            "aoi_ss": float(aoi[int(0.75 * K):].mean())}
