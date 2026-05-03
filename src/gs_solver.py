"""Static Grossman-Stiglitz fixed-point solver (per period t).

Implements the closed-form coefficients in main.tex eqs. (5)-(7):
    Sigma_I = 1 / (tau_v + tau_eta + tau_p)
    Sigma_U = 1 / (tau_v + tau_p)
    alpha_z = 1 / [ lam/(Sigma_I + sigma_eps2) + (1-lam)/(Sigma_U + sigma_eps2) ]
    alpha_v = alpha_z * [ lam*tau_eta + (lam + (1-lam)*Sigma_U/Sigma_I)*tau_p + tau_v ] / Rf
    tau_p   = alpha_v^2 / (alpha_z^2 * sigma_z2)             (fixed-point condition)

Strategy: bracket the residual h(tau_p) = g(tau_p) - tau_p on a log grid,
then refine each sign-change with Brent. The system generically has two
fixed points: a low-tau_p equilibrium (uninformative, R_y = 1/tau_p large)
and a high-tau_p one (informative, R_y small). We return the larger ---
this is the GS / Hellwig equilibrium with informative prices, and the only
one where the empirical Kalman filter has enough signal to track p_t.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq


@dataclass
class GSSolution:
    tau_p: float
    alpha_v: float
    alpha_z: float
    Sigma_I: float
    Sigma_U: float
    R_GS: float
    converged: bool


def _coefs(tau_p, tau_v, tau_eta, lam, sigma_eps2, sigma_z2, Rf):
    Sigma_I = 1.0 / (tau_v + tau_eta + tau_p)
    Sigma_U = 1.0 / (tau_v + tau_p)
    alpha_z = 1.0 / (lam / (Sigma_I + sigma_eps2) + (1.0 - lam) / (Sigma_U + sigma_eps2))
    alpha_v = alpha_z * (
        lam * tau_eta + (lam + (1.0 - lam) * Sigma_U / Sigma_I) * tau_p + tau_v
    ) / Rf
    return alpha_v, alpha_z, Sigma_I, Sigma_U


def _residual(tau_p, tau_v, tau_eta, lam, sigma_eps2, sigma_z2, Rf):
    alpha_v, alpha_z, *_ = _coefs(tau_p, tau_v, tau_eta, lam, sigma_eps2, sigma_z2, Rf)
    return alpha_v * alpha_v / (alpha_z * alpha_z * sigma_z2) - tau_p


def _residual_vec(tp_arr, tau_v, tau_eta, lam, sigma_eps2, sigma_z2, Rf):
    Sigma_I = 1.0 / (tau_v + tau_eta + tp_arr)
    Sigma_U = 1.0 / (tau_v + tp_arr)
    alpha_z = 1.0 / (lam / (Sigma_I + sigma_eps2) + (1.0 - lam) / (Sigma_U + sigma_eps2))
    alpha_v = alpha_z * (
        lam * tau_eta + (lam + (1.0 - lam) * Sigma_U / Sigma_I) * tp_arr + tau_v
    ) / Rf
    return alpha_v * alpha_v / (alpha_z * alpha_z * sigma_z2) - tp_arr


_GRID = np.geomspace(1e-8, 1e8, 60)


def solve_gs(
    sigma_v2: float,
    sigma_z2: float,
    lam: float,
    sigma_eps2: float,
    sigma_eta2: float,
    Rf: float,
    gamma: float = 2.0,         # absorbed in writeup's closed form; kept for record
    tol: float = 1e-10,
    use_cache: bool = True,
) -> GSSolution:
    if use_cache:
        return _solve_gs_cached(
            round(sigma_v2, 6), round(sigma_z2, 6), round(lam, 4),
            round(sigma_eps2, 6), round(sigma_eta2, 6), round(Rf, 6),
        )
    return _solve_gs_impl(sigma_v2, sigma_z2, lam, sigma_eps2, sigma_eta2, Rf, tol)


@lru_cache(maxsize=8192)
def _solve_gs_cached(sigma_v2, sigma_z2, lam, sigma_eps2, sigma_eta2, Rf):
    return _solve_gs_impl(sigma_v2, sigma_z2, lam, sigma_eps2, sigma_eta2, Rf, 1e-10)


def _solve_gs_impl(sigma_v2, sigma_z2, lam, sigma_eps2, sigma_eta2, Rf, tol):
    if min(sigma_v2, sigma_z2, sigma_eps2, sigma_eta2, Rf) <= 0:
        return GSSolution(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)
    tau_v = 1.0 / sigma_v2
    tau_eta = 1.0 / sigma_eta2
    args = (tau_v, tau_eta, lam, sigma_eps2, sigma_z2, Rf)

    h = _residual_vec(_GRID, *args)
    finite = np.isfinite(h)
    sign_changes = np.where(finite[:-1] & finite[1:] & (h[:-1] * h[1:] < 0))[0]
    if len(sign_changes) == 0:
        return GSSolution(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    i = sign_changes[-1]   # largest fixed point: informative-prices equilibrium
    try:
        tau_p = brentq(_residual, _GRID[i], _GRID[i + 1], args=args, xtol=tol)
    except (ValueError, RuntimeError):
        return GSSolution(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)

    alpha_v, alpha_z, Sigma_I, Sigma_U = _coefs(tau_p, *args)
    R_GS = (alpha_z / alpha_v) ** 2 * sigma_z2
    return GSSolution(
        tau_p=tau_p, alpha_v=alpha_v, alpha_z=alpha_z,
        Sigma_I=Sigma_I, Sigma_U=Sigma_U, R_GS=R_GS, converged=True,
    )


def _selftest():
    base = dict(sigma_v2=1.0, sigma_z2=20.0, lam=0.5, sigma_eps2=1.0,
                sigma_eta2=1.0, Rf=1.0)
    sol = solve_gs(**base)
    assert sol.converged, "base case should converge"
    assert sol.tau_p > 0 and sol.R_GS > 0
    print(f"base: tau_p={sol.tau_p:.4f}, R_GS={sol.R_GS:.4f}, "
          f"alpha_v={sol.alpha_v:.4f}, alpha_z={sol.alpha_z:.4f}")

    sols_z = [solve_gs(**{**base, "sigma_z2": sz}) for sz in (10.0, 20.0, 50.0)]
    R_vals = [s.R_GS for s in sols_z]
    tau_vals = [s.tau_p for s in sols_z]
    print(f"sigma_z2 in (10,20,50): R_GS = {[round(r,4) for r in R_vals]}")
    print(f"sigma_z2 in (10,20,50): tau_p = {[round(t,4) for t in tau_vals]}")
    # high-FP / informative equilibrium: tau_p rises with sigma_z2 (more noise
    # demand to absorb -> larger informativeness factor in the equilibrium)
    assert tau_vals[0] < tau_vals[1] < tau_vals[2], "tau_p (high FP) rises with sigma_z2"

    sols_l = [solve_gs(**{**base, "lam": l}) for l in (0.25, 0.5, 0.75)]
    tau_l = [s.tau_p for s in sols_l]
    print(f"lam in (0.25,0.5,0.75): tau_p = {[round(t,4) for t in tau_l]}")

    print("gs_solver self-test OK")


if __name__ == "__main__":
    _selftest()
