"""Kalman filter / smoother for the three specifications in main.tex.

State equation (all specs):  v_{t+1} = rho_v * v_t + xi_t,  xi ~ N(0, sigma_xi2)

Observation:
  - vanilla:        y_t = v_t + u_t,         u ~ N(0, R)              (R free)
  - one-state GS:   y_t = v_t + u_t,         u ~ N(0, R_t^GS)         (R_t^GS from solve_gs)
  - two-state GS:   y_t = v_t + u_t          R_t^GS depends on n_t
                    q_t = a_q + b_q n_t + omega_t   (extra observable)
                    n_{t+1} = rho_n n_t + zeta_t

For the GS specs, the per-period sigma_v2 fed into solve_gs is the predicted
variance P_{t|t-1}.  In the two-state spec we use a two-step quasi-procedure:
filter n_t from q_t with a linear KF, then plug hat{n}_{t|t} into
sigma_z,t^2 = sigma_z0^2 * exp(n_t) and run the v_t filter.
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
    # populated only for two-state spec
    n_filt: Optional[np.ndarray] = None
    n_pred: Optional[np.ndarray] = None
    Pn_filt: Optional[np.ndarray] = None
    Pn_pred: Optional[np.ndarray] = None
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
    sigma_z2: float = 20.0       # one-state GS only
    sigma_z0_2: float = 20.0     # two-state baseline
    sigma_v2_floor: float = 0.01 # min sigma_v^2 fed to GS solver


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


def kf_gs_one_state(
    p: np.ndarray, rho_v: float, sigma_xi2: float, deep: DeepParams,
    alpha_0: float = 0.0,
) -> KFOutput:
    """One-state GS-Kalman: p_t observed, transformed to y_t = (p - a0)/alpha_v_t."""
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
            sigma_z2=deep.sigma_z2,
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
        loglik += -0.5 * (np.log(2.0 * np.pi * S_t) + nu_t * nu_t / S_t)
        v_prev, P_prev = v_f, P_f

    out = KFOutput(v_filt, v_pred, P_filt, P_pred, K, S, nu, R_t, loglik)
    out.alpha_v_t = alpha_v_arr
    return out


def kf_gs_two_state(
    p: np.ndarray, q: np.ndarray, theta: dict, deep: DeepParams,
    alpha_0: float = 0.0,
) -> KFOutput:
    """Two-step quasi-Kalman: filter n_t from q_t, plug in, then filter v_t.

    theta keys: rho_v, sigma_xi2, rho_n, sigma_zeta2, a_q, b_q, sigma_q2, sigma_z0_2
    """
    T = len(p)
    rho_n = theta["rho_n"]; sigma_zeta2 = theta["sigma_zeta2"]
    a_q = theta.get("a_q", 0.0); b_q = theta["b_q"]; sigma_q2 = theta["sigma_q2"]
    sigma_z0_2 = theta.get("sigma_z0_2", deep.sigma_z0_2)

    n_R = np.full(T, sigma_q2)
    n_y = (q - a_q) / b_q
    n_kf = _kf_scalar(n_y, rho_n, sigma_zeta2, n_R * (1.0 / (b_q * b_q)))

    sigma_z2_t = sigma_z0_2 * np.exp(n_kf.v_filt)

    rho_v = theta["rho_v"]; sigma_xi2 = theta["sigma_xi2"]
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
            sigma_z2=sigma_z2_t[t],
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
        loglik += -0.5 * (np.log(2.0 * np.pi * S_t) + nu_t * nu_t / S_t)
        v_prev, P_prev = v_f, P_f

    out = KFOutput(v_filt, v_pred, P_filt, P_pred, K, S, nu, R_t,
                   loglik + n_kf.loglik)
    out.n_filt = n_kf.v_filt; out.n_pred = n_kf.v_pred
    out.Pn_filt = n_kf.P_filt; out.Pn_pred = n_kf.P_pred
    out.sigma_z2_t = sigma_z2_t
    out.alpha_v_t = alpha_v_arr
    return out


def rts_smoother(out: KFOutput, rho: float) -> tuple[np.ndarray, np.ndarray]:
    T = len(out.v_filt)
    v_smooth = np.empty(T); P_smooth = np.empty(T)
    v_smooth[-1], P_smooth[-1] = out.v_filt[-1], out.P_filt[-1]
    for t in range(T - 2, -1, -1):
        P_p_next = rho * rho * out.P_filt[t] + (out.P_pred[t + 1] - rho * rho * out.P_filt[t])
        # equivalently P_pred[t+1]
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

    # MLE check on small grid
    from scipy.optimize import minimize_scalar
    def negll(R_try):
        return -kf_vanilla(y, rho_v, sigma_xi2, R_try).loglik
    res = minimize_scalar(negll, bounds=(1e-4, 5.0), method="bounded")
    print(f"MLE recovers R: true=0.50, fit={res.x:.4f}")
    assert abs(res.x - R) < 0.05, "MLE should recover R"
    print("kalman self-test OK")


if __name__ == "__main__":
    _selftest()
