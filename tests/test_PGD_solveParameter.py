import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import pytest
from PGD.solve_parameter import compute_left_coefficients, compute_RHS, build_Lbda
from PGD.solve_time import build_D
from reference.numerical_integration import build_integration_weights

rng = np.random.default_rng(2)


# ---------- helpers ----------
def random_spd(m):
    A = rng.standard_normal((m, m))
    return A @ A.T + m * np.eye(m)


def make_modes(n_modes, nx, n_steps, n_mu):
    X_list = [rng.standard_normal(nx) for _ in range(n_modes)]
    T_list = []
    for _ in range(n_modes):
        T = rng.standard_normal(n_steps + 1)
        T[0] = 0.0                                  # zero initial condition
        T_list.append(T)
    L_list = [rng.standard_normal(n_mu) for _ in range(n_modes)]
    return X_list, T_list, L_list


def make_problem(n_modes, nx=6, n_steps=40, n_mu=9):
    """ Random but reproducible problem. Returns a dict with everything build_Lbda needs. """
    dt = 1.0 / n_steps
    t = np.linspace(0, 1, n_steps + 1)
    mu = np.linspace(0.5, 2.0, n_mu)
    X_list, T_list, L_list = make_modes(n_modes, nx, n_steps, n_mu)
    T = rng.standard_normal(n_steps + 1)
    T[0] = 0.0
    return dict(
        X=rng.standard_normal(nx), T=T,
        X_list=X_list, T_list=T_list, Lbda_list=L_list,
        M=random_spd(nx), K=random_spd(nx),
        D=build_D(n_steps, dt), w_t=build_integration_weights(t),
        Q=rng.standard_normal(nx), g_t=np.sin(2 * np.pi * t[1:]) + 0.3,
        parameter_grid=mu, dt=dt, n_steps=n_steps,
    )


def call_build(p, **override):
    args = {k: p[k] for k in ("X", "T", "X_list", "T_list", "Lbda_list", "M", "K",
                              "D", "w_t", "Q", "g_t", "parameter_grid")}
    args.update(override)
    return build_Lbda(**args)


def reference_Lbda(p):
    """ Independent implementation: explicit loops, np.diff instead of D, no compute_integral. """
    X, T, M, K, Q, g, w, dt = p["X"], p["T"], p["M"], p["K"], p["Q"], p["g_t"], p["w_t"], p["dt"]
    out = np.zeros(len(p["parameter_grid"]))
    for j, alpha in enumerate(p["parameter_grid"]):
        dT = np.diff(T) / dt
        left = (X @ M @ X) * np.sum(w[1:] * T[1:] * dT) \
             + alpha * (X @ K @ X) * np.sum(w[1:] * T[1:] ** 2)
        rhs = (X @ Q) * np.sum(w[1:] *