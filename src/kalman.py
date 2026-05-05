"""Kalman filter / smoother for the three specifications in the project plan.

State equation (all specs):  v_{t+1} = rho_v * v_t + xi_t,  xi ~ N(0, sigma_xi2)

Observation:
  - vanilla:        y_t = v_t + u_t,         u ~ N(0, R)              (R free, diagnostic)
  - regime GS:      y_t = v_t + u_t,         u ~ N(0, R_t^GS)
                    sigma_z,t^2 = sigma_z_L2*(1-D_t) + sigma_z_H2*D_t
  - proxy  GS:      y_t = v_t + u_t,         u ~ N(0, R_t^GS)
                    sigma_z,t^2 = sigma_z0_2 * exp(c * q_t)

For the GS specs, the per-period sigma_v2 fed into solve_gs is the predicted
variance P_{t|t-1}.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .gs_solver import solve_gs


@dataclass
class KFOutput:
    v_filt: np.ndarray
    v_pred: np.ndarray
    P_filt: np.ndarray
    P_pred: np.ndarray
    K: np.ndarray
    S: np.ndarray
    nu: np.ndarray
    R_t: np.ndarray
    loglik: float
    sigma_z2_t: Optional[np.ndarray] = None
    # GS price coefficient per period (None for vanilla); used to map v_filt
    # back into p-units: p_implied = alpha_0 + alpha_v_t * v_filt
    alpha_v_t: Optional[np.ndarray] = None


@dataclass
class DeepParams:
    """Calibrated GS primitives (held fixed during MLE)."""
    lam: float = 0.5
    sigma_eps2: float = 1.0
    sigma_eta2: float = 1.0
    Rf: float = 1.0
    gamma: float = 2.0
    sigma_v2_floor: float = 0.01  # min sigma_v^2 fed to GS solver


def _kf_scalar(
    y: np.ndarray, rho: float, Q: float, R_seq: np.ndarray,
    v0: float = 0.0, P0: Optional[float] = None,
) -> KFOutput:
    T = len(y)
    if P0 is None:
        P0 = Q / max(1.0 - rho * rho, 1e-8)
    v_filt = np.empty(T); v_pred = np.empty(T)
    P_filt = np.empty(T); P_pred = np.empty(T)
    K = np.empty(T); S = np.empty(T); nu = np.empty(T); R_t = np.empty(T)
    loglik = 0.0

    v_prev, P_prev = v0, P0
    for t in range(T):
        v_p = rho * v_prev
        P_p = rho * rho * P_prev + Q
        v_pred[t], P_pred[t] = v_p, P_p

        Rt = R_seq[t]
        R_t[t] = Rt
        S_t = P_p + Rt
        nu_t = y[t] - v_p
        K_t = P_p / S_t
        v_f = v_p + K_t * nu_t
        P_f = (1.0 - K_t) * P_p

        v_filt[t], P_filt[t], K[t], S[t], nu[t] = v_f, P_f, K_t, S_t, nu_t
        loglik += -0.5 * (np.log(2.0 * np.pi * S_t) + nu_t * nu_t / S_t)
        v_prev, P_prev = v_f, P_f

    return KFOutput(v_filt, v_pred, P_filt, P_pred, K, S, nu, R_t, loglik)


def kf_vanilla(y: np.ndarray, rho_v: float, sigma_xi2: float, R: float) -> KFOutput:
    R_seq = np.full(len(y), R)
    return _kf_scalar(y, rho_v, sigma_xi2, R_seq)


def _kf_gs_with_sigma_z(
    p: np.ndarray, sigma_z2_seq: np.ndarray,
    rho_v: float, sigma_xi2: float, deep: DeepParams,
    alpha_0: float = 0.0,
) -> KFOutput:
    """Per-period GS-Kalman driven by an exogenous sigma_z2_t sequence.

    For each t: solve the static GS fixed point with sigma_v^2 = max(P_{t|t-1},
    floor) and the supplied sigma_z2_t -> get alpha_v_t and R_t^GS, then run
    the standard scalar KF update on y_t = (p_t - alpha_0)/alpha_v_t.

    When the GS fixed point fails (sigma_z^2 below the informative-prices
    threshold), R is set to 1e6 so the filter discounts the period and the
    likelihood penalizes the corner, preventing MLE from exploiting it.
    """
    T = len(p)
    v_filt = np.empty(T); v_pred = np.empty(T)
    P_filt = np.empty(T); P_pred = np.empty(T)
    K = np.empty(T); S = np.empty(T); nu = np.empty(T); R_t = np.empty(T)
    alpha_v_arr = np.empty(T)
    loglik = 0.0

    P0 = sigma_xi2 / max(1.0 - rho_v * rho_v, 1e-8)
    v_prev, P_prev = 0.0, P0

    for t in range(T):
        v_p = rho_v * v_prev
        P_p = rho_v * rho_v * P_prev + sigma_xi2
        v_pred[t], P_pred[t] = v_p, P_p

        sigma_v2_used = max(P_p, deep.sigma_v2_floor)
        sol = solve_gs(
            sigma_v2=sigma_v2_used,
            sigma_z2=float(sigma_z2_seq[t]),
            lam=deep.lam,
            sigma_eps2=deep.sigma_eps2,
            sigma_eta2=deep.sigma_eta2,
            Rf=deep.Rf,
            gamma=deep.gamma,
        )
        if not sol.converged or sol.alpha_v <= 0:
            R_eff, alpha_v_t = 1e6, 1.0
        else:
            R_eff = sol.R_GS
            alpha_v_t = sol.alpha_v

        y_t = (p[t] - alpha_0) / alpha_v_t
        S_t = P_p + R_eff
        nu_t = y_t - v_p
        K_t = P_p / S_t
        v_f = v_p + K_t * nu_t
        P_f = (1.0 - K_t) * P_p

        v_filt[t], P_filt[t], K[t], S[t], nu[t], R_t[t] = v_f, P_f, K_t, S_t, nu_t, R_eff
        alpha_v_arr[t] = alpha_v_t
        # Likelihood is for p_t (the observed data), not the rescaled y_t.
        # p_t - alpha_0 ~ N(alpha_v_t * v_p, alpha_v_t^2 * S_t), so the
        # log-density of p_t equals the log-density of y_t minus log(alpha_v_t)
        # (change-of-variables Jacobian). Without this term the optimizer can
        # drive alpha_v_t -> infinity (sigma_z^2 -> infinity) to inflate the
        # apparent likelihood.
        loglik += -0.5 * (np.log(2.0 * np.pi * S_t) + nu_t * nu_t / S_t) - np.log(alpha_v_t)
        v_prev, P_prev = v_f, P_f

    out = KFOutput(v_filt, v_pred, P_filt, P_pred, K, S, nu, R_t, loglik)
    out.alpha_v_t = alpha_v_arr
    out.sigma_z2_t = np.asarray(sigma_z2_seq, dtype=float).copy()
    return out


def kf_gs_regime(
    p: np.ndarray, D: np.ndarray, theta: dict, deep: DeepParams,
    alpha_0: float = 0.0,
) -> KFOutput:
    """Regime-based GS-Kalman.

    theta keys: rho_v, sigma_xi2, sigma_z_L2, sigma_z_H2.
    D[t] in {0,1} is the observed high-noise regime indicator.
    """
    rho_v = float(theta["rho_v"]); sigma_xi2 = float(theta["sigma_xi2"])
    sL2 = float(theta["sigma_z_L2"]); sH2 = float(theta["sigma_z_H2"])
    D_arr = np.asarray(D, dtype=float)
    sigma_z2_seq = sL2 * (1.0 - D_arr) + sH2 * D_arr
    return _kf_gs_with_sigma_z(p, sigma_z2_seq, rho_v, sigma_xi2, deep, alpha_0)


def kf_gs_proxy(
    p: np.ndarray, q: np.ndarray, theta: dict, deep: DeepParams,
    alpha_0: float = 0.0,
) -> KFOutput:
    """Proxy-based GS-Kalman with sigma_z,t^2 = sigma_z0_2 * exp(c * q_t).

    theta keys: rho_v, sigma_xi2, sigma_z0_2, c.
    """
    rho_v = float(theta["rho_v"]); sigma_xi2 = float(theta["sigma_xi2"])
    s0 = float(theta["sigma_z0_2"]); c = float(theta["c"])
    q_arr = np.asarray(q, dtype=float)
    # clip exponent to keep solve_gs healthy on outliers
    expo = np.clip(c * q_arr, -10.0, 10.0)
    sigma_z2_seq = s0 * np.exp(expo)
    return _kf_gs_with_sigma_z(p, sigma_z2_seq, rho_v, sigma_xi2, deep, alpha_0)


def rts_smoother(out: KFOutput, rho: float) -> tuple[np.ndarray, np.ndarray]:
    T = len(out.v_filt)
    v_smooth = np.empty(T); P_smooth = np.empty(T)
    v_smooth[-1], P_smooth[-1] = out.v_filt[-1], out.P_filt[-1]
    for t in range(T - 2, -1, -1):
        P_p_next = out.P_pred[t + 1]
        J = rho * out.P_filt[t] / max(P_p_next, 1e-12)
        v_smooth[t] = out.v_filt[t] + J * (v_smooth[t + 1] - out.v_pred[t + 1])
        P_smooth[t] = out.P_filt[t] + J * J * (P_smooth[t + 1] - P_p_next)
    return v_smooth, P_smooth


def _selftest():
    rng = np.random.default_rng(0)
    T = 2000
    rho_v, sigma_xi2, R = 0.95, 0.1, 0.5
    v = np.zeros(T)
    for t in range(1, T):
        v[t] = rho_v * v[t - 1] + rng.normal(0, np.sqrt(sigma_xi2))
    y = v + rng.normal(0, np.sqrt(R), T)

    out = kf_vanilla(y, rho_v, sigma_xi2, R)
    rmse = np.sqrt(np.mean((out.v_filt - v) ** 2))
    v_s, _ = rts_smoother(out, rho_v)
    rmse_s = np.sqrt(np.mean((v_s - v) ** 2))
    print(f"vanilla KF: filt RMSE={rmse:.4f}, smooth RMSE={rmse_s:.4f}, "
          f"loglik={out.loglik:.2f}")
    assert rmse_s < rmse, "smoother should beat filter"
    assert rmse < np.std(v), "filter should beat naive zero estimator"

    from scipy.optimize import minimize_scalar
    def negll(R_try):
        return -kf_vanilla(y, rho_v, sigma_xi2, R_try).loglik
    res = minimize_scalar(negll, bounds=(1e-4, 5.0), method="bounded")
    print(f"MLE recovers R: true=0.50, fit={res.x:.4f}")
    assert abs(res.x - R) < 0.05, "MLE should recover R"
    print("kalman self-test OK")


if __name__ == "__main__":
    _selftest()
