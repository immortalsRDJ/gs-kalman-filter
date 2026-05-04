"""MLE wrappers for the three Kalman specifications.

Uses L-BFGS-B with explicit box constraints on each parameter rather than
unbounded reparameterization. The bounds rule out degenerate corners
(rho -> +/-1, sigma^2 -> 0, b_q -> infinity) where the likelihood ridge
makes one of the state components vanish.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .kalman import (
    DeepParams, kf_gs_one_state, kf_gs_two_state, kf_vanilla,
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


def _violates_noise_state_restrictions(rho_n: float, sigma_zeta2: float,
                                       std_cap: float = 1.0) -> bool:
    if abs(rho_n) >= 1.0 or sigma_zeta2 <= 0.0:
        return True
    unc_var = sigma_zeta2 / max(1.0 - rho_n * rho_n, 1e-12)
    return np.sqrt(unc_var) > std_cap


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


def fit_one_state_gs(
    p: np.ndarray, deep: DeepParams, alpha_0: float = 0.0,
    n_starts: int = 3, seed: int = 1,
) -> FitResult:
    T = len(p)
    rng = np.random.default_rng(seed)
    var_p = float(np.var(p, ddof=1))
    # Tight bounds: persistent state with non-trivial innovation variance,
    # so the filter is forced to actually track p_t rather than collapsing
    # to a constant state.
    bounds = [(0.90, 0.999),                   # rho_v: persistent
              (1e-2 * var_p, 1.0 * var_p)]     # sigma_xi^2: nontrivial

    def neg_ll(theta):
        rho_v, sigma_xi2 = theta
        try:
            return -kf_gs_one_state(p, rho_v, sigma_xi2, deep, alpha_0).loglik
        except Exception:
            return 1e12

    inits = [
        np.array([0.95, 0.05 * var_p]),
        np.array([0.98, 0.02 * var_p]),
        np.array([0.92, 0.20 * var_p]),
    ][:n_starts]
    for k in range(max(0, n_starts - len(inits))):
        inits.append(np.array([
            rng.uniform(0.7, 0.99), rng.uniform(0.01, 0.5) * var_p,
        ]))

    best = None
    for x0 in inits:
        res = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 100, "ftol": 1e-7})
        if best is None or res.fun < best.fun:
            best = res

    rho_v, sigma_xi2 = best.x
    theta = {"rho_v": float(rho_v), "sigma_xi2": float(sigma_xi2)}
    aic, bic = _aic_bic(-best.fun, 2, T)
    return FitResult(theta, -best.fun, 2, aic, bic, best.success)


def fit_two_state_gs(
    p: np.ndarray, q: np.ndarray, deep: DeepParams, alpha_0: float = 0.0,
    n_starts: int = 3, seed: int = 2,
) -> FitResult:
    T = len(p)
    rng = np.random.default_rng(seed)
    var_p = float(np.var(p, ddof=1))
    var_q = float(np.var(q, ddof=1))
    bounds = [
        (0.90, 0.999),                    # rho_v: persistent
        (1e-2 * var_p, 1.0 * var_p),      # sigma_xi^2: nontrivial
        (-0.999, 0.999),                  # rho_n: stationary
        (1e-2 * var_q, 1.0 * var_q),      # sigma_zeta^2: nontrivial
        (0.3, 3.0),                       # b_q: O(1) loading
        (1e-2 * var_q, 1.0 * var_q),      # sigma_q^2
    ]

    def unpack(x):
        return {
            "rho_v": float(x[0]), "sigma_xi2": float(x[1]),
            "rho_n": float(x[2]), "sigma_zeta2": float(x[3]),
            "a_q": 0.0, "b_q": float(x[4]),
            "sigma_q2": float(x[5]), "sigma_z0_2": float(deep.sigma_z0_2),
        }

    def neg_ll(x):
        try:
            theta = unpack(x)
            if _violates_noise_state_restrictions(theta["rho_n"], theta["sigma_zeta2"]):
                return 1e12
            return -kf_gs_two_state(p, q, theta, deep, alpha_0).loglik
        except Exception:
            return 1e12

    inits = [
        np.array([0.95, 0.05 * var_p, 0.90, 0.05 * var_q, 1.0, 0.5 * var_q]),
        np.array([0.98, 0.02 * var_p, 0.95, 0.02 * var_q, 1.5, 0.3 * var_q]),
        np.array([0.92, 0.10 * var_p, 0.75, 0.10 * var_q, 0.7, 0.7 * var_q]),
    ][:n_starts]

    best = None
    for x0 in inits:
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 150, "ftol": 1e-7})
        if best is None or res.fun < best.fun:
            best = res

    theta = unpack(best.x)
    aic, bic = _aic_bic(-best.fun, 6, T)
    return FitResult(theta, -best.fun, 6, aic, bic, best.success)


def latent_state_unconditional_variance(rho_v: float, sigma_xi2: float) -> float:
    return float(sigma_xi2 / max(1.0 - rho_v * rho_v, 1e-12))


def calibrate_sigma_eps2_from_vanilla(rho_v: float, sigma_xi2: float) -> float:
    return latent_state_unconditional_variance(rho_v, sigma_xi2)


def calibrate_sigma_z2_to_match_var(
    p: np.ndarray,
    deep: DeepParams,
    rho_v: float,
    sigma_xi2: float,
    target_R: float,
    initial_grid=(10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0),
) -> float:
    from .gs_solver import solve_gs

    p = np.asarray(p, dtype=float)
    vanilla = kf_vanilla(p, rho_v, sigma_xi2, target_R)

    def mean_gs_variance(sigma_z2: float) -> float:
        vals = []
        for P_p in vanilla.P_pred:
            sol = solve_gs(
                sigma_v2=max(float(P_p), deep.sigma_v2_floor),
                sigma_z2=sigma_z2,
                lam=deep.lam,
                sigma_eps2=deep.sigma_eps2,
                sigma_eta2=deep.sigma_eta2,
                Rf=deep.Rf,
                gamma=deep.gamma,
            )
            if (not sol.converged) or (not np.isfinite(sol.R_GS)):
                return np.inf
            vals.append(sol.R_GS)
        return float(np.mean(vals))

    best_z, best_obj = None, np.inf
    for sigma_z2 in initial_grid:
        mean_R = mean_gs_variance(float(sigma_z2))
        obj = (mean_R - target_R) ** 2 if np.isfinite(mean_R) else np.inf
        if obj < best_obj:
            best_obj, best_z = obj, float(sigma_z2)

    log_lo = np.log(min(initial_grid))
    log_hi = np.log(max(initial_grid))

    def objective(log_sigma_z2: float) -> float:
        sigma_z2 = float(np.exp(log_sigma_z2))
        mean_R = mean_gs_variance(sigma_z2)
        if not np.isfinite(mean_R):
            return 1e12
        return (mean_R - target_R) ** 2

    res = minimize_scalar(objective, bounds=(log_lo, log_hi), method="bounded")
    if res.success:
        refined = float(np.exp(res.x))
        refined_obj = objective(res.x)
        if refined_obj < best_obj:
            best_z = refined
    return float(best_z if best_z is not None else initial_grid[len(initial_grid) // 2])
