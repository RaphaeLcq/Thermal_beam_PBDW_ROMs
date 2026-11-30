#  AI Generated

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import pytest
from PGD.solve_spatial import compute_left_matrix, compute_RHS, solve_spatial
from PGD.solve_time import build_D
from reference.numerical_integration import build_integration_weights

rng = np.random.default_rng(3)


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


def make_problem(n_modes, nx=7, n_steps=40, n_mu=9):
    """ Random but reproducible problem. Returns a dict with everything solve_spatial needs. """
    dt = 1.0 / n_steps
    t = np.linspace(0, 1, n_steps + 1)
    mu = np.linspace(0.5, 2.0, n_mu)
    X_list, T_list, L_list = make_modes(n_modes, nx, n_steps, n_mu)
    T = rng.standard_normal(n_steps + 1)
    T[0] = 0.0
    return dict(
        T=T, Lbda=rng.standard_normal(n_mu),
        X_list=X_list, T_list=T_list, Lbda_list=L_list,
        M=random_spd(nx), K=random_spd(nx),
        D=build_D(n_steps, dt), w_t=build_integration_weights(t),
        mu=mu, w_mu=build_integration_weights(mu),
        Q=rng.standard_normal(nx), g_t=np.sin(2 * np.pi * t[1:]) + 0.3,
        dt=dt, n_steps=n_steps, nx=nx,
    )


KEYS = ("T", "Lbda", "X_list", "T_list", "Lbda_list", "M", "K", "D", "w_t",
        "mu", "w_mu", "Q", "g_t")


def call_solve(p, **override):
    args = {k: p[k] for k in KEYS}
    args.update(override)
    return solve_spatial(**args)


def reference_X(p):
    """ Independent implementation: explicit loops, np.diff instead of D, no compute_integral. """
    T, L, mu, w, wm, dt = p["T"], p["Lbda"], p["mu"], p["w_t"], p["w_mu"], p["dt"]
    dT = np.diff(T) / dt
    A = np.sum(w[1:] * T[1:] * dT) * np.sum(wm * L ** 2)
    B = np.sum(w[1:] * T[1:] ** 2) * np.sum(wm * mu * L ** 2)
    rhs = p["Q"] * np.sum(w[1:] * T[1:] * p["g_t"]) * np.sum(wm * L)
    for Xk, Tk, Lk in zip(p["X_list"], p["T_list"], p["Lbda_list"]):
        dTk = np.diff(Tk) / dt
        cM = np.sum(w[1:] * T[1:] * dTk) * np.sum(wm * L * Lk)
        cK = np.sum(w[1:] * T[1:] * Tk[1:]) * np.sum(wm * mu * L * Lk)
        rhs = rhs - cM * (p["M"] @ Xk) - cK * (p["K"] @ Xk)
    return np.linalg.solve(A * p["M"] + B * p["K"], rhs)


def galerkin_projection(p, X):
    """ Residual of the full PDE (previous modes + new mode), projected on T*Lbda and
        integrated in time and parameter. Returns a vector over spatial nodes. """
    mu, dt = p["mu"], p["dt"]
    U = np.einsum("i,x,j->ixj", p["T"], X, p["Lbda"])
    for Xk, Tk, Lk in zip(p["X_list"], p["T_list"], p["Lbda_list"]):
        U += np.einsum("i,x,j->ixj", Tk, Xk, Lk)

    dU = (U[1:] - U[:-1]) / dt                                       # (n_steps, nx, n_mu)
    R = (np.einsum("xy,iyj->ixj", p["M"], dU)
         + np.einsum("xy,iyj,j->ixj", p["K"], U[1:], mu)
         - np.einsum("x,i,j->ixj", p["Q"], p["g_t"], np.ones(len(mu))))

    return np.einsum("ixj,i,i,j,j->x", R, p["T"][1:], p["w_t"][1:], p["Lbda"], p["w_mu"])


# ---------- shapes and basic properties ----------
@pytest.mark.parametrize("n_modes", [0, 2])
def test_output_shape_and_finite(n_modes):
    p = make_problem(n_modes)
    X = call_solve(p)
    assert X.shape == (p["nx"],)
    assert np.all(np.isfinite(X))


def test_left_matrix_symmetric_and_spd_for_increasing_T():
    p = make_problem(0)
    t = np.linspace(0, 1, p["n_steps"] + 1)
    A = compute_left_matrix(p["M"], p["K"], t, p["D"], p["w_t"], np.ones(len(p["mu"])),
                            p["mu"], p["w_mu"])
    assert np.allclose(A, A.T)
    assert np.all(np.linalg.eigvalsh(A) > 0)


def test_left_matrix_is_combination_of_M_and_K():
    p = make_problem(0)
    A0 = compute_left_matrix(p["M"], np.zeros_like(p["K"]), p["T"], p["D"], p["w_t"],
                             p["Lbda"], p["mu"], p["w_mu"])
    B0 = compute_left_matrix(np.zeros_like(p["M"]), p["K"], p["T"], p["D"], p["w_t"],
                             p["Lbda"], p["mu"], p["w_mu"])
    full = compute_left_matrix(p["M"], p["K"], p["T"], p["D"], p["w_t"],
                               p["Lbda"], p["mu"], p["w_mu"])
    assert np.allclose(A0 + B0, full)


# ---------- comparison with an independent implementation ----------
@pytest.mark.parametrize("n_modes", [0, 1, 3])
def test_matches_reference_implementation(n_modes):
    p = make_problem(n_modes)
    assert np.allclose(call_solve(p), reference_X(p), rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("n_modes", [0, 1, 3])
def test_solution_satisfies_linear_system(n_modes):
    p = make_problem(n_modes)
    X = call_solve(p)
    A = compute_left_matrix(p["M"], p["K"], p["T"], p["D"], p["w_t"], p["Lbda"],
                            p["mu"], p["w_mu"])
    rhs = compute_RHS(p["T"], p["Lbda"], p["X_list"], p["T_list"], p["Lbda_list"],
                      p["M"], p["K"], p["D"], p["w_t"], p["mu"], p["w_mu"], p["Q"], p["g_t"])
    assert np.allclose(A @ X, rhs)


# ---------- Galerkin orthogonality (validates the equation itself) ----------
@pytest.mark.parametrize("n_modes", [0, 1, 3])
def test_galerkin_orthogonality(n_modes):
    p = make_problem(n_modes)
    X = call_solve(p)
    assert np.allclose(galerkin_projection(p, X), 0.0, atol=1e-8)


@pytest.mark.parametrize("n_modes", [0, 2])
def test_galerkin_orthogonality_with_dirichlet(n_modes):
    """ On the free dofs only: the constrained rows are not part of the problem. """
    p = make_problem(n_modes)
    dofs = np.array([0, p["nx"] - 1])
    X = call_solve(p, dirichlet_dofs=dofs)
    free = np.setdiff1d(np.arange(p["nx"]), dofs)
    assert np.allclose(galerkin_projection(p, X)[free], 0.0, atol=1e-8)


# ---------- Dirichlet handling ----------
def test_dirichlet_dofs_are_zero():
    p = make_problem(2)
    dofs = np.array([0, p["nx"] - 1])
    X = call_solve(p, dirichlet_dofs=dofs)
    assert np.all(X[dofs] == 0.0)
    assert np.all(X[np.setdiff1d(np.arange(p["nx"]), dofs)] != 0.0)


def test_dirichlet_matches_reduced_system():
    p = make_problem(2)
    dofs = np.array([0, p["nx"] - 1])
    free = np.setdiff1d(np.arange(p["nx"]), dofs)
    A = compute_left_matrix(p["M"], p["K"], p["T"], p["D"], p["w_t"], p["Lbda"],
                            p["mu"], p["w_mu"])
    rhs = compute_RHS(p["T"], p["Lbda"], p["X_list"], p["T_list"], p["Lbda_list"],
                      p["M"], p["K"], p["D"], p["w_t"], p["mu"], p["w_mu"], p["Q"], p["g_t"])
    X_expected = np.zeros(p["nx"])
    X_expected[free] = np.linalg.solve(A[np.ix_(free, free)], rhs[free])
    assert np.allclose(call_solve(p, dirichlet_dofs=dofs), X_expected)


def test_empty_dirichlet_equals_none():
    p = make_problem(1)
    assert np.allclose(call_solve(p, dirichlet_dofs=np.array([], dtype=int)), call_solve(p))


# ---------- structural properties ----------
def test_linear_in_source():
    p = make_problem(0)
    X1 = call_solve(p)
    assert np.allclose(2.5 * X1, call_solve(p, g_t=2.5 * p["g_t"]))
    assert np.allclose(3.0 * X1, call_solve(p, Q=3.0 * p["Q"]))


def test_zero_source_no_modes_gives_zero():
    p = make_problem(0)
    assert np.allclose(call_solve(p, Q=np.zeros_like(p["Q"])), 0.0)


@pytest.mark.parametrize("n_modes", [0, 2])
def test_scaling_T_and_Lbda(n_modes):
    """ Left side scales like sT^2 sL^2, right side like sT sL, so X scales like 1/(sT sL). """
    p = make_problem(n_modes)
    X = call_solve(p)
    sT, sL = 4.0, 0.5
    assert np.allclose(call_solve(p, T=sT * p["T"]), X / sT)
    assert np.allclose(call_solve(p, Lbda=sL * p["Lbda"]), X / sL)
    assert np.allclose(call_solve(p, T=sT * p["T"], Lbda=sL * p["Lbda"]), X / (sT * sL))


@pytest.mark.parametrize("n_modes", [0, 2])
def test_sign_flip_of_T_or_Lbda_flips_X(n_modes):
    """ The left side is even in T and in Lbda, the right side is odd in each. """
    p = make_problem(n_modes)
    X = call_solve(p)
    assert np.allclose(call_solve(p, T=-p["T"]), -X)
    assert np.allclose(call_solve(p, Lbda=-p["Lbda"]), -X)


def test_no_K_gives_M_solve():
    """ With K = 0 the system is A M X = RHS, with no mode coupling through K. """
    p = make_problem(0)
    K0 = np.zeros_like(p["K"])
    X = call_solve(p, K=K0)
    dT = np.diff(p["T"]) / p["dt"]
    A = np.sum(p["w_t"][1:] * p["T"][1:] * dT) * np.sum(p["w_mu"] * p["Lbda"] ** 2)
    rhs = p["Q"] * np.sum(p["w_t"][1:] * p["T"][1:] * p["g_t"]) * np.sum(p["w_mu"] * p["Lbda"])
    assert np.allclose(A * (p["M"] @ X), rhs)


def test_previous_modes_matter():
    """ Guards against ignoring X_k, T_k or Lbda_k in the sum. """
    p = make_problem(2)
    X = call_solve(p)
    assert not np.allclose(X, call_solve(p, X_list=[], T_list=[], Lbda_list=[]))
    assert not np.allclose(X, call_solve(p, Lbda_list=[2 * Lk for Lk in p["Lbda_list"]]))
    assert not np.allclose(X, call_solve(p, T_list=[2 * Tk for Tk in p["T_list"]]))


def test_K_term_uses_K_not_M():
    """ Swapping K for M must change the result (catches an X M X_k typo in the K term). """
    p = make_problem(2)
    assert not np.allclose(call_solve(p), call_solve(p, K=p["M"]))


def test_previous_mode_contribution_is_additive():
    """ The RHS is affine in the previous modes: the contribution of two modes is the sum
        of the contributions of each one taken alone. """
    p = make_problem(2)
    kw = dict(M=p["M"], K=p["K"], D=p["D"], w_t=p["w_t"], mu=p["mu"], w_mu=p["w_mu"],
              Q=p["Q"], g_t=p["g_t"])
    r0 = compute_RHS(p["T"], p["Lbda"], [], [], [], **kw)
    r_all = compute_RHS(p["T"], p["Lbda"], p["X_list"], p["T_list"], p["Lbda_list"], **kw)
    r_sum = r0.copy()
    for Xk, Tk, Lk in zip(p["X_list"], p["T_list"], p["Lbda_list"]):
        r_sum += compute_RHS(p["T"], p["Lbda"], [Xk], [Tk], [Lk], **kw) - r0
    assert np.allclose(r_all, r_sum)


def test_inputs_not_mutated():
    p = make_problem(2)
    snap = {k: np.copy(p[k]) for k in ("T", "Lbda", "M", "K", "Q", "g_t", "w_t", "mu", "w_mu")}
    X_copy = [np.copy(Xk) for Xk in p["X_list"]]
    call_solve(p)
    for k, v in snap.items():
        assert np.array_equal(p[k], v)
    for Xk, Xc in zip(p["X_list"], X_copy):
        assert np.array_equal(Xk, Xc)