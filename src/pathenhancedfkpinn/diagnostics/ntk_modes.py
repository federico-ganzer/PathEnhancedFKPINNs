"""Spectrum of a data term's Gauss-Newton operator on an x grid at one time slice, with the
frequency content of each eigen-direction (no training; d = 1).

The derivative-level data term sum_n w_n mean_i (d^n e(x_i))^2 has residual rows
r = [sqrt(w_n / n_x) d^n u_theta(x_i, t)], n = 0..N. Its Gauss-Newton matrix R R^T (R = dr/dtheta)
shares its non-zero spectrum with the discretised K M_N (K the NTK, M_N the level operator); N = 0
is the point loss (K alone). For eigenpair (s_i^2, U_i) the parameter direction is
V_i = R^T U_i / s_i and the function it moves is f_i = J_0 V_i. Its effective frequency
k_eff = ||J_1 V_i|| / (pi ||J_0 V_i||) equals k for sin(k pi x).

Weights: heat Parseval w_n = tau^n / n!, tau = 2 nu t. The spectrum depends on the problem only
through tau and N; the roughness k only sets which part of it the solution needs (k_eff <= k).
J is taken in the network's float32; R R^T, its eigenpairs and k_eff are float64.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree


def level_jacobians(u: Callable, params, x: np.ndarray, t: float, N: int) -> list[np.ndarray]:
    """[J_0, ..., J_N], J_n[i] = d/dtheta d^n u_theta / dx^n at (x_i, t); each (n_x, n_params) float64."""
    tt = jnp.asarray(t, jnp.float64)
    fns = [lambda p, xi: u(p, xi[None], tt)]
    for _ in range(N):
        fns.append((lambda f: lambda p, xi: jax.grad(f, argnums=1)(p, xi))(fns[-1]))
    xs = jnp.asarray(x, jnp.float64)
    out = []
    for f in fns:
        row = lambda xi, f=f: ravel_pytree(jax.grad(f)(params, xi))[0]  # noqa: E731
        out.append(np.asarray(jax.jit(jax.vmap(row))(xs), dtype=np.float64))
    return out


def parseval(tau: float, N: int) -> np.ndarray:
    return np.array([tau**n / math.factorial(n) for n in range(N + 1)], np.float64)


def operator_spectrum(Js: list[np.ndarray], w: np.ndarray, r_max: int | None = None, k_from=None) -> dict:
    """Eigenvalues (descending) of R R^T, R = stack(sqrt(w_n / n_x) Js[n]), and k_eff of each
    eigen-direction from k_from = (J_0, J_1) (default Js[0], Js[1]; pass it when the rows are not
    the derivative levels, e.g. the PDE residual)."""
    n_x = Js[0].shape[0]
    F0, F1 = k_from if k_from is not None else (Js[0], Js[1])
    R = np.concatenate([np.sqrt(wn / n_x) * Js[n] for n, wn in enumerate(w)], axis=0)
    ev, U = np.linalg.eigh(R @ R.T)
    order = np.argsort(ev)[::-1][: r_max or len(ev)]
    ev, U = ev[order], U[:, order]
    ok = ev > 1e-15 * ev[0]  # below this the direction is float64 round-off: k_eff = nan
    k_eff = np.full(ev.shape, np.nan)
    V = (R.T @ U[:, ok]) / np.sqrt(ev[ok])[None, :]  # parameter directions (n_params, r)
    k_eff[ok] = np.linalg.norm(F1 @ V, axis=0) / (np.pi * np.linalg.norm(F0 @ V, axis=0))
    return {"ev": ev, "k_eff": k_eff}


def resolved_count(ev: np.ndarray, k_eff: np.ndarray, k: float, cutoff: float = 1e-8) -> int:
    """Number of resolved directions (ev > cutoff * lambda_1) with k_eff <= k."""
    return int(((ev > cutoff * ev[0]) & (np.nan_to_num(k_eff, nan=np.inf) <= k)).sum())
