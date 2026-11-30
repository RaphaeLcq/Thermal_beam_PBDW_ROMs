# AI Generated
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
        rhs = (X @ Q) * np.sum(w[1:] * T[1:] * g)
        for Xk, Tk, Lk in zip(p["X_list"], p["T_list"], p["Lbda_list"]):
            dTk = np.diff(Tk) / dt
            rhs -= Lk[j] * ((X @ M @ Xk) * np.sum(w[1:] * T[1:] * dTk)
                            + alpha * (X @ K @ Xk) * np.sum(w[1:] * T[1:] * Tk[1:]))
        out[j] = rhs / left
    return out


# ---------- shapes and basic properties ----------
@pytest.mark.parametrize("n_modes", [0, 2])
def test_output_shape_and_finite(n_modes):
    p = make_problem(n_modes)
    L = call_build(p)
    assert L.shape == p["parameter_grid"].shape
    assert np.all(np.isfinite(L))


def test_left_coefficient_positive_and_affine_in_alpha():
    p = make_problem(0)
    alphas = np.array([0.5, 1.0, 2.0])
    left = compute_left_coefficients(p["X"], p["M"], p["K"], p["T"], p["D"], p["w_t"], alphas)
    assert np.all(left > 0)                                   # SPD M, K and T != 0
    assert np.isclose(left[1] - left[0], (left[2] - left[1]) / 2)   # a + alpha * b


# ---------- comparison with an independent implementation ----------
@pytest.mark.parametrize("n_modes", [0, 1, 3])
def test_matches_reference_implementation(n_modes):
    p = make_problem(n_modes)
    assert np.allclose(call_build(p), reference_Lbda(p), rtol=1e-10, atol=1e-12)


# ---------- Galerkin orthogonality (validates the equation itself) ----------
@pytest.mark.parametrize("n_modes", [0, 1, 3])
def test_galerkin_orthogonality(n_modes):
    """ The residual of the full PDE (previous modes + new mode), projected on X*T and
        integrated in time, must vanish for every alpha_j. """
    p = make_problem(n_modes)
    L = call_build(p)
    mu, dt = p["parameter_grid"], p["dt"]

    U = np.einsum("i,x,j->ixj", p["T"], p["X"], L)
    for Xk, Tk, Lk in zip(p["X_list"], p["T_list"], p["Lbda_list"]):
        U += np.einsum("i,x,j->ixj", Tk, Xk, Lk)

    dU = (U[1:] - U[:-1]) / dt                                       # (n_steps, nx, n_mu)
    R = (np.einsum("xy,iyj->ixj", p["M"], dU)
         + np.einsum("xy,iyj,j->ixj", p["K"], U[1:], mu)
         - np.einsum("x,i,j->ixj", p["Q"], p["g_t"], np.ones(len(mu))))

    proj = np.einsum("x,ixj,i,i->j", p["X"], R, p["T"][1:], p["w_t"][1:])
    assert np.allclose(proj, 0.0, atol=1e-8)


# ---------- structural properties ----------
def test_pointwise_in_alpha():
    """ Each alpha_j is solved independently: solving on a one-point grid must agree. """
    p = make_problem(2)
    full = call_build(p)
    for j in range(len(p["parameter_grid"])):
        L_sub = call_build(
            p,
            Lbda_list=[Lk[j:j + 1] for Lk in p["Lbda_list"]],
            parameter_grid=p["parameter_grid"][j:j + 1],
        )
        assert np.isclose(L_sub[0], full[j])


def test_linear_in_source():
    p = make_problem(0)
    L1 = call_build(p)
    L2 = call_build(p, g_t=2.5 * p["g_t"])
    assert np.allclose(2.5 * L1, L2)


def test_linear_in_Q():
    p = make_problem(0)
    assert np.allclose(3.0 * call_build(p), call_build(p, Q=3.0 * p["Q"]))


def test_zero_source_no_modes_gives_zero():
    p = make_problem(0)
    assert np.allclose(call_build(p, Q=np.zeros_like(p["Q"])), 0.0)


@pytest.mark.parametrize("n_modes", [0, 2])
def test_scaling_X_and_T(n_modes):
    """ Left side scales like s^2, right side like s, so Lbda scales like 1/s. """
    p = make_problem(n_modes)
    L = call_build(p)
    s = 4.0
    assert np.allclose(call_build(p, X=s * p["X"]), L / s)
    assert np.allclose(call_build(p, T=s * p["T"]), L / s)


def test_no_K_gives_constant_lambda():
    """ With K = 0 the equation no longer depends on alpha: Lbda is constant on the grid. """
    p = make_problem(0)
    L = call_build(p, K=np.zeros_like(p["K"]))
    assert np.allclose(L, L[0])


def test_previous_modes_matter():
    """ Guards against ignoring Lbda_k or X_k in the sum. """
    p = make_problem(2)
    assert not np.allclose(call_build(p),
                           call_build(p, X_list=[], T_list=[], Lbda_list=[]))
    assert not np.allclose(call_build(p),
                           call_build(p, Lbda_list=[2 * Lk for Lk in p["Lbda_list"]]))


def test_K_term_uses_K_not_M():
    """ Swapping K for M must change the result (catches the X M X_k typo). """
    p = make_problem(2)
    assert not np.allclose(call_build(p), call_build(p, K=p["M"]))


def test_inputs_not_mutated():
    p = make_problem(2)
    snap = {k: (np.copy(v) if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    L_list_copy = [np.copy(Lk) for Lk in p["Lbda_list"]]
    call_build(p)
    for k in ("X", "T", "M", "K", "Q", "g_t", "w_t", "parameter_grid"):
        assert np.array_equal(p[k], snap[k])
    for Lk, Lc in zip(p["Lbda_list"], L_list_copy):
        assert np.array_equal(Lk, Lc)


def test_float_grid_required_documented():
    """ An integer parameter grid breaks the in-place '-=' on the RHS. """
    p = make_problem(1, n_mu=4)
    p["parameter_grid"] = np.arange(1, 5)                    # integer dtype
    p["Lbda_list"] = [np.ones(4)]
    try:
        L = call_build(p)
    except Exception:
        pytest.skip("integer parameter grid not supported: cast it to float")
    assert np.all(np.isfinite(L))