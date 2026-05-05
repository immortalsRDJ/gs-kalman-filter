"""MLE wrappers for the three Kalman specifications.

Three models:
    1. Vanilla Kalman with constant R (diagnostic).
    2. Regime GS-Kalman: sigma_z,t^2 = sigma_z_L^2*(1-D_t) + sigma_z_H^2*D_t.
    3. Proxy  GS-Kalman: sigma_z,t^2 = sigma_z0^2 * exp(c * q_t).

L-BFGS-B with explicit box constraints on each parameter is used. Bounds rule
out degenerate corners (rho -> +/-1, sigma^2 -> 0) where the likelihood ridge
makes the state component vanish.

The vanilla R is reported but is no longer used to anchor sigma_z^2: the
project plan reframes the vanilla fit as a diagnostic that hits the lower
bound of R.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .kalman import (
    DeepParams, kf_gs_proxy, kf_gs_regime, kf_vanilla,
)


@dataclass
class FitResult:
    theta: dict
    loglik: float
    n_params: int
    aic: float
    bic: float
    converged: bool


def _aic_bic(loglik: float, k: int, T: int) -> tuple[float, float]:
    return 2 * k - 2 * loglik, k * np.log(T) - 2 * loglik


def fit_vanilla(
    y: np.ndarray, n_starts: int = 3, seed: int = 0,
) -> FitResult:
    T = len(y)
    rng = np.random.default_rng(seed)
    var_y = float(np.var(y, ddof=1))
    bounds = [(0.50, 0.999),                  # rho_v
              (1e-4 * var_y, 2.0 * var_y),    # sigma_xi^2
              (1e-3 * var_y, 5.0 * var_y)]    # R

    def neg_ll(theta):
        rho_v, sigma_xi2, R = theta
        try:
            return -kf_vanilla(y, rho_v, sigma_xi2, R).loglik
        except Exception:
            return 1e12

    inits = [
        np.array([0.95, 0.05 * var_y, 0.5 * var_y]),
        np.array([0.98, 0.02 * var_y, 0.2 * var_y]),
        np.array([0.90, 0.10 * var_y, 1.0 * var_y]),
    ][:n_starts]
    for k in range(max(0, n_starts - len(inits))):
        inits.append(np.array([
            rng.uniform(0.7, 0.99),
            rng.uniform(0.01, 0.5) * var_y,
            rng.uniform(0.05, 2.0) * var_y,
        ]))

    best = None
    for x0 in inits:
        res = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 100, "ftol": 1e-7})
        if best is None or res.fun < best.fun:
            best = res

    rho_v, sigma_xi2, R = best.x
    theta = {"rho_v": float(rho_v), "sigma_xi2": float(sigma_xi2), "R": float(R)}
    aic, bic = _aic_bic(-best.fun, 3, T)
    return FitResult(theta, -best.fun, 3, aic, bic, best.success)


def fit_regime_gs(
    p: np.ndarray, D: np.ndarray, deep: DeepParams, alpha_0: float = 0.0,
    n_starts: int = 3, seed: int = 1,
) -> FitResult:
    """Estimate (rho_v, sigma_xi2, sigma_z_L2, sigma_z_H2) by MLE.

    Log-parameterized: optimize over (rho_v, log_sigma_xi2, log_sigma_z_L2,
    log_delta) where sigma_z_H2 = sigma_z_L2 + exp(log_delta). The log scale
    avoids ill-conditioning from sigma_z^2 ranging over several orders of
    magnitude, and side-steps the GS-solver cache's 6-decimal rounding (a
    finite-difference perturbation in linear space at sigma_z^2~=100 would
    be smaller than the cache's resolution and produce zero gradient).
    """
    T = len(p)
    rng = np.random.default_rng(seed)
    var_p = float(np.var(p, ddof=1))
    D_arr = np.asarray(D, dtype=float)

    log_var_p = np.log(var_p)
    bounds = [
        (0.85, 0.9995),                                  # rho_v
        (np.log(1e-2 * var_p), np.log(1.0 * var_p)),     # log sigma_xi^2
        (np.log(1e-3), np.log(1e5)),                     # log sigma_z_L^2
        (np.log(1e-4), np.log(1e5)),                     # log delta
    ]

    def unpack(x):
        sxi2 = float(np.exp(x[1]))
        sL2 = float(np.exp(x[2]))
        delta = float(np.exp(x[3]))
        return {
            "rho_v": float(x[0]),
            "sigma_xi2": sxi2,
            "sigma_z_L2": sL2,
            "sigma_z_H2": sL2 + delta,
        }

    def neg_ll(x):
        try:
            theta = unpack(x)
            return -kf_gs_regime(p, D_arr, theta, deep, alpha_0).loglik
        except Exception:
            return 1e12

    inits = [
        np.array([0.97, np.log(0.05 * var_p), np.log(20.0),  np.log(20.0)]),
        np.array([0.99, np.log(0.02 * var_p), np.log(5.0),   np.log(50.0)]),
        np.array([0.95, np.log(0.10 * var_p), np.log(100.0), np.log(100.0)]),
    ][:n_starts]
    for k in range(max(0, n_starts - len(inits))):
        inits.append(np.array([
            rng.uniform(0.92, 0.99),
            np.log(rng.uniform(0.01, 0.5) * var_p),
            rng.uniform(np.log(1.0), np.log(500.0)),
            rng.uniform(np.log(1.0), np.log(500.0)),
        ]))

    best = None
    for x0 in inits:
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 300, "ftol": 1e-8, "eps": 1e-4})
        if best is None or res.fun < best.fun:
            best = res

    theta = unpack(best.x)
    aic, bic = _aic_bic(-best.fun, 4, T)
    return FitResult(theta, -best.fun, 4, aic, bic, best.success)


def fit_proxy_gs(
    p: np.ndarray, q: np.ndarray, deep: DeepParams, alpha_0: float = 0.0,
    n_starts: int = 3, seed: int = 2,
) -> FitResult:
    """Estimate (rho_v, sigma_xi2, sigma_z0_2, c) by MLE.

    sigma_z,t^2 = sigma_z0_2 * exp(c * q_t), where q_t is a demeaned proxy
    (here, demeaned log NYSE turnover). Optimized over
    (rho_v, log_sigma_xi2, log_sigma_z0_2, c).
    """
    T = len(p)
    rng = np.random.default_rng(seed)
    var_p = float(np.var(p, ddof=1))
    q_arr = np.asarray(q, dtype=float)

    bounds = [
        (0.85, 0.9995),                                  # rho_v
        (np.log(1e-2 * var_p), np.log(1.0 * var_p)),     # log sigma_xi^2
        (np.log(1e-3), np.log(1e5)),                     # log sigma_z0^2
        (-3.0, 3.0),                                     # c
    ]

    def unpack(x):
        return {
            "rho_v": float(x[0]),
            "sigma_xi2": float(np.exp(x[1])),
            "sigma_z0_2": float(np.exp(x[2])),
            "c": float(x[3]),
        }

    def neg_ll(x):
        try:
            theta = unpack(x)
            return -kf_gs_proxy(p, q_arr, theta, deep, alpha_0).loglik
        except Exception:
            return 1e12

    inits = [
        np.array([0.97, np.log(0.05 * var_p), np.log(20.0),   0.5]),
        np.array([0.99, np.log(0.02 * var_p), np.log(5.0),    1.0]),
        np.array([0.95, np.log(0.10 * var_p), np.log(100.0),  0.0]),
    ][:n_starts]
    for k in range(max(0, n_starts - len(inits))):
        inits.append(np.array([
            rng.uniform(0.92, 0.99),
            np.log(rng.uniform(0.01, 0.5) * var_p),
            rng.uniform(np.log(1.0), np.log(500.0)),
            rng.uniform(-1.5, 1.5),
        ]))

    best = None
    for x0 in inits:
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 300, "ftol": 1e-8, "eps": 1e-4})
        if best is None or res.fun < best.fun:
            best = res

    theta = unpack(best.x)
    aic, bic = _aic_bic(-best.fun, 4, T)
    return FitResult(theta, -best.fun, 4, aic, bic, best.success)


def latent_state_unconditional_variance(rho_v: float, sigma_xi2: float) -> float:
    return float(sigma_xi2 / max(1.0 - rho_v * rho_v, 1e-12))


def calibrate_sigma_eps2_from_vanilla(rho_v: float, sigma_xi2: float) -> float:
    return latent_state_unconditional_variance(rho_v, sigma_xi2)
