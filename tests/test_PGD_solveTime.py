# AI generated

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import pytest
from PGD.solve_time import build_D, compute_left_coefficients, compute_RHS, implicit_euler
from reference.numerical_integration import build_integration_weights

rng = np.random.default_rng(0)


# ---------- helpers ----------
def random_spd(m):
    A = rng.standard_normal((m, m))
    return A @ A.T + m * np.eye(m)


def make_modes(n_modes, nx, n_steps, n_mu):
    X_list = [rng.standard_normal(nx) for _ in range(n_modes)]
    T_list = []
    for _ in range(n_modes):
        T = rng.standard_normal(n_steps + 1)
        T[0] = 0.0                      # zero initial condition
        T_list.append(T)
    L_list = [rng.standard_normal(n_mu) for _ in range(n_modes)]
    return X_list, T_list, L_list


# ---------- D matrix ----------
def test_D_structure():
    D = build_D(5, 0.1)
    assert np.allclose(np.diag(D), 10.0)
    assert np.allclose(np.diag(D, k=-1), -10.0)
    assert np.allclose(np.triu(D, k=1), 0.0)


# ---------- scalar ODE with analytic solution ----------
def scalar_problem(n_steps):
    """ M=1, K=1, one dof, no previous modes, g=1:
        a T' + b T = c   ->  T = c/b (1 - exp(-b t / a)) """
    t = np.linspace(0, 1, n_steps + 1)
    dt = 1.0 / n_steps
    mu = np.linspace(1.0, 2.0, 21)
    w_mu = build_integration_weights(mu)
    M = np.array([[2.0]])
    K = np.array([[3.0]])
    X = np.array([1.5])
    Q = np.array([0.7])
    Lbda = 1.0 + mu**2
    D = build_D(n_steps, dt)
    g_t = np.ones(n_steps)

    a, b = compute_left_coefficients(X, M, K, Lbda, mu, w_mu)
    from reference.numerical_integration import compute_integral
    c = (X @ Q) * compute_integral(Lbda, w_mu)

    T = implicit_euler(X, Lbda, [], [], [], M, K, D, mu, w_mu, Q, g_t)
    T_exact = c / b * (1 - np.exp(-b * t / a))
    return T, T_exact


def test_scalar_ode_matches_analytic():
    T, T_exact = scalar_problem(2000)
    assert T[0] == 0.0
    assert np.max(np.abs(T - T_exact)) < 5e-3


def test_scalar_ode_first_order_convergence():
    errs = []
    for n_steps in (100, 200, 400):
        T, T_exact = scalar_problem(n_steps)
        errs.append(np.max(np.abs(T - T_exact)))
    # first-order: error ratio ~ 2 when dt is halved
    assert 1.8 < errs[0] / errs[1] < 2.2
    assert 1.8 < errs[1] / errs[2] < 2.2


# ---------- brute-force Galerkin check (validates RHS with previous modes) ----------
@pytest.mark.parametrize("n_modes", [0, 1, 3])
def test_galerkin_orthogonality(n_modes):
    nx, n_steps, n_mu = 6, 50, 9
    dt = 1.0 / n_steps
    t = np.linspace(0, 1, n_steps + 1)
    mu = np.linspace(0.5, 2.0, n_mu)
    w_mu = build_integration_weights(mu)
    M, K = random_spd(nx), random_spd(nx)
    Q = rng.standard_normal(nx)
    g_t = np.sin(2 * np.pi * t[1:]) + 0.3
    D = build_D(n_steps, dt)

    X_list, T_list, L_list = make_modes(n_modes, nx, n_steps, n_mu)
    X = rng.standard_normal(nx)
    Lbda = rng.standard_normal(n_mu)

    T = implicit_euler(X, Lbda, X_list, T_list, L_list, M, K, D, mu, w_mu, Q, g_t)
    assert T.shape == (n_steps + 1,)
    assert T[0] == 0.0

    # full tensor U[i, x, j] = sum_k T_k[i] X_k[x] L_k[j] + T[i] X[x] Lbda[j]
    U = np.einsum("i,x,j->ixj", T, X, Lbda)
    for Xk, Tk, Lk in zip(X_list, T_list, L_list):
        U += np.einsum("i,x,j->ixj", Tk, Xk, Lk)

    dU = (U[1:] - U[:-1]) / dt                                  # (n_steps, nx, n_mu)
    R = (np.einsum("xy,iyj->ixj", M, dU)
         + np.einsum("xy,iyj,j->ixj", K, U[1:], mu)
         - np.einsum("x,i,j->ixj", Q, g_t, np.ones(n_mu)))

    # projection on X * Lbda, integrated over mu, at every time step
    proj = np.einsum("x,ixj,j,j->i", X, R, Lbda, w_mu)
    assert np.allclose(proj, 0.0, atol=1e-8)


# ---------- consistency ----------
def test_linear_in_source():
    nx, n_steps, n_mu = 4, 30, 7
    dt = 1.0 / n_steps
    mu = np.linspace(1, 2, n_mu)
    w_mu = build_integration_weights(mu)
    M, K = random_spd(nx), random_spd(nx)
    Q = rng.standard_normal(nx)
    X, Lbda = rng.standard_normal(nx), rng.standard_normal(n_mu)
    D = build_D(n_steps, dt)
    g = rng.standard_normal(n_steps)

    T1 = implicit_euler(X, Lbda, [], [], [], M, K, D, mu, w_mu, Q, g)
    T2 = implicit_euler(X, Lbda, [], [], [], M, K, D, mu, w_mu, Q, 2.5 * g)
    assert np.allclose(2.5 * T1, T2)


def test_zero_source_zero_modes_gives_zero():
    nx, n_steps, n_mu = 4, 20, 5
    mu = np.linspace(1, 2, n_mu)
    w_mu = build_integration_weights(mu)
    D = build_D(n_steps, 1 / n_steps)
    T = implicit_euler(np.ones(nx), np.ones(n_mu), [], [], [],
                       random_spd(nx), random_spd(nx), D, mu, w_mu,
                       np.zeros(nx), np.ones(n_steps))
    assert np.allclose(T, 0.0)