# AI Generated
import os
import sys
import copy

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import matplotlib
matplotlib.use("Agg")          # plt.show() becomes a no-op in tests
import numpy as np
import pytest
import scipy.linalg

from POD import POD as pod_module
from utils import parameter_grid

rng = np.random.default_rng(1)


# ============================== helpers ==============================
def random_spd(m):
    A = rng.standard_normal((m, m))
    return A @ A.T + m * np.eye(m)


def full_euler(M, K, F, alpha, n_steps, dt):
    """ Full-order implicit Euler for M u' + alpha K u = F, u(0) = 0.
        Same scheme as POD.solve_timestep, without the reduction. """
    lu = scipy.linalg.lu_factor(M + dt * alpha * K)
    u = np.zeros((n_steps + 1, M.shape[0]))
    for i in range(n_steps):
        u[i + 1] = scipy.linalg.lu_solve(lu, M @ u[i] + dt * F)
    return u


def rel_err(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ====================== unit tests: POD class alone ======================
def test_methods_require_built_pod():
    pod = pod_module.POD()
    with pytest.raises(Exception):
        pod.truncate_basis(1)
    with pytest.raises(Exception):
        pod.reconstruct_full_vector(np.ones(1))
    with pytest.raises(Exception):
        pod.set_reduced_matrices(np.eye(2), np.eye(2), np.ones(2))
    with pytest.raises(Exception):
        pod.approximate_timespace(1.0, 5, 0.1)


def test_basis_orthonormal_and_singular_values_match_svd():
    S = rng.standard_normal((15, 40))
    pod = pod_module.POD()
    pod.build_POD(S, tol=0)

    assert pod.N_POD == 15
    assert pod.basis.shape == (15, 15)
    assert np.allclose(pod.basis.T @ pod.basis, np.eye(15), atol=1e-10)

    sv = np.linalg.svd(S, compute_uv=False)
    assert np.allclose(pod.singular_values, sv)
    assert np.all(np.diff(pod.singular_values) <= 0)


def test_rank_detection_on_low_rank_data():
    rank = 5
    U, _ = np.linalg.qr(rng.standard_normal((30, rank)))
    V, _ = np.linalg.qr(rng.standard_normal((60, rank)))
    s = 10.0 ** -np.arange(rank)                      # 1, 1e-1, ..., 1e-4
    S = (U * s) @ V.T

    pod = pod_module.POD()
    pod.build_POD(S, tol=1e-12)
    assert pod.N_POD == rank


def test_larger_tolerance_keeps_fewer_modes():
    S = rng.standard_normal((20, 50)) * (0.5 ** np.arange(20))[:, None]
    ranks = []
    for tol in (0, 1e-12, 1e-8, 1e-4, 1e-2):
        pod = pod_module.POD()
        pod.build_POD(S, tol=tol)
        ranks.append(pod.N_POD)
    assert all(r1 >= r2 for r1, r2 in zip(ranks, ranks[1:]))
    assert ranks[0] == 20 and ranks[-1] < 20


@pytest.mark.parametrize("r", [1, 3, 7])
def test_eckart_young_truncation_error(r):
    """ ||S - Phi Phi^T S||_F^2 = sum of discarded sigma_i^2. """
    S = rng.standard_normal((20, 50)) * (0.6 ** np.arange(20))[:, None]
    sv = np.linalg.svd(S, compute_uv=False)

    pod = pod_module.POD()
    pod.build_POD(S, tol=0)
    pod.truncate_basis(r)

    err = np.linalg.norm(S - pod.basis @ (pod.basis.T @ S))
    assert np.isclose(err, np.sqrt(np.sum(sv[r:] ** 2)), rtol=1e-8)


def test_truncate_basis_consistency_and_errors():
    pod = pod_module.POD()
    pod.build_POD(rng.standard_normal((10, 30)), tol=0)
    pod.truncate_basis(4)
    assert pod.N_POD == 4
    assert pod.basis.shape == (10, 4)
    assert pod.singular_values.shape == (4,)
    with pytest.raises(Exception):
        pod.truncate_basis(5)                         # more than currently cached


def test_reconstruct_full_vector():
    pod = pod_module.POD()
    pod.build_POD(rng.standard_normal((10, 30)), tol=0)
    pod.truncate_basis(3)
    coeffs = rng.standard_normal(3)
    assert np.allclose(pod.reconstruct_full_vector(coeffs), pod.basis @ coeffs)


def test_reduced_matrices_are_galerkin_projections():
    pod = pod_module.POD()
    pod.build_POD(rng.standard_normal((10, 30)), tol=0)
    pod.truncate_basis(4)
    M, K, F = random_spd(10), random_spd(10), rng.standard_normal(10)
    pod.set_reduced_matrices(M, K, F)

    Phi = pod.basis
    assert np.allclose(pod.reduced_M, Phi.T @ M @ Phi)
    assert np.allclose(pod.reduced_K, Phi.T @ K @ Phi)
    assert np.allclose(pod.reduced_F, Phi.T @ F)
    assert np.allclose(pod.reduced_K, pod.reduced_K.T)          # symmetry kept
    assert np.all(np.linalg.eigvalsh(pod.reduced_K) > 0)        # SPD kept


def test_full_basis_reproduces_full_order_model():
    """ If the basis spans the whole space, POD == FOM exactly (up to round-off).
        This validates solve_timestep and approximate_timespace end to end. """
    n_dof, n_steps, dt, alpha = 8, 50, 0.01, 0.7
    pod = pod_module.POD()
    pod.build_POD(rng.standard_normal((n_dof, 40)), tol=0)
    assert pod.N_POD == n_dof

    M, K, F = random_spd(n_dof), random_spd(n_dof), rng.standard_normal(n_dof)
    pod.set_reduced_matrices(M, K, F)

    u_pod = pod.approximate_timespace(alpha, n_steps, dt)
    u_fom = full_euler(M, K, F, alpha, n_steps, dt)

    assert u_pod.shape == (n_steps + 1, n_dof)
    assert np.allclose(u_pod[0], 0.0)
    assert np.allclose(u_pod, u_fom, atol=1e-9)


def test_truncate_after_reduced_matrices_is_consistent():

    pod = pod_module.POD()
    pod.build_POD(rng.standard_normal((10, 30)), tol=0)
    pod.set_reduced_matrices(random_spd(10), random_spd(10), rng.standard_normal(10))
    pod.truncate_basis(4)
    assert pod.reduced_K is None and pod.reduced_F is None and pod.reduced_M is None
    
    pod = pod_module.POD()
    pod.build_POD(rng.standard_normal((10, 30)), tol=0)
    pod.set_reduced_matrices(random_spd(10), random_spd(10), rng.standard_normal(10))
    pod.truncate_basis(4, random_spd(10), random_spd(10), rng.standard_normal(10))
    assert pod.reduced_K.shape == (4,4) and pod.reduced_M.shape == (4,4) and pod.reduced_F.shape == (4,)


@pytest.mark.parametrize("relative", [True, False])
def test_energy_plot_smoke(relative):
    pod = pod_module.POD()
    pod.build_POD(rng.standard_normal((10, 30)), tol=0)
    pod.plot_energy_histogram(relative=relative)      # must not raise


# ============================ PDE integration ============================
from config import c, q, L, N, n_steps, dt, t
from reference import mesh, assembly
from utils import reference_sol
from POD import build_snapshots

# Tune these to your problem
ENERGY_TOL        = 1e-8     # retained-energy criterion
PDE_REL_ERR_TOL   = 1e-2     # POD vs analytic solution, alpha inside training range
N_TRAIN           = 8
ALPHA_RANGE       = (8e-2, 1.2e-1)
ALPHA_TEST        = 1.07e-1  # deliberately not on the training grid


@pytest.fixture(scope="module")
def pde():
    x, h, elements = mesh.build_mesh(L, N)
    M, K = assembly.assemble_matrices(elements, h)
    F = assembly.assemble_load(N, q, c)
    grid = parameter_grid.generate_paramer_grid(*ALPHA_RANGE, N_TRAIN)
    snaps = build_snapshots.generate_snapshots(grid, x, t, q, c)
    pod = pod_module.POD()
    pod.build_POD(snaps, tol=0)
    return dict(x=x, M=M, K=K, F=F, snaps=snaps, pod=pod)


def test_snapshot_shape(pde):
    assert pde["snaps"].shape == (N + 1, N_TRAIN * (n_steps + 1))


def test_energy_criterion_bounds_projection_error(pde):
    """ Discarded energy <= tol * total  =>  relative projection error <= sqrt(tol). """
    S = pde["snaps"]
    pod = pod_module.POD()
    pod.build_POD(S, tol=ENERGY_TOL)

    total = np.sum(np.linalg.svd(S, compute_uv=False) ** 2)
    retained = np.sum(pod.singular_values ** 2) / total
    assert retained >= 1 - ENERGY_TOL

    proj_err = np.linalg.norm(S - pod.basis @ (pod.basis.T @ S)) / np.linalg.norm(S)
    assert proj_err <= np.sqrt(ENERGY_TOL) * (1 + 1e-6)


def test_pod_error_decreases_with_number_of_modes(pde):
    u_fom = full_euler(pde["M"], pde["K"], pde["F"], ALPHA_TEST, n_steps, dt)

    errs = []
    max_modes = pde["pod"].N_POD
    for r in sorted({2, 4, 8, 12, min(20, max_modes)}):
        pod = copy.deepcopy(pde["pod"])
        pod.truncate_basis(r)
        pod.set_reduced_matrices(pde["M"], pde["K"], pde["F"])
        u_pod = pod.approximate_timespace(ALPHA_TEST, n_steps, dt)
        errs.append(rel_err(u_pod, u_fom))

    # allow tiny slack: Galerkin error is not strictly monotone in theory
    assert all(e2 <= e1 * 1.001 + 1e-12 for e1, e2 in zip(errs, errs[1:])), errs


def test_pod_matches_analytic_solution_at_unseen_parameter(pde):
    pod = pod_module.POD()
    pod.build_POD(pde["snaps"], tol=ENERGY_TOL)
    pod.set_reduced_matrices(pde["M"], pde["K"], pde["F"])

    u_pod = pod.approximate_timespace(ALPHA_TEST, n_steps, dt)
    u_ref = reference_sol.ref_sol(pde["x"], t, q, c, ALPHA_TEST, L, 50)

    assert u_pod.shape == u_ref.shape
    assert rel_err(u_pod, u_ref) < PDE_REL_ERR_TOL


def test_pod_at_training_parameter_is_at_least_as_good(pde):
    """ At a training parameter the snapshot is in the span, so error should not be worse
        than at an unseen parameter by a large factor. """
    pod = pod_module.POD()
    pod.build_POD(pde["snaps"], tol=ENERGY_TOL)
    pod.set_reduced_matrices(pde["M"], pde["K"], pde["F"])

    def err_at(alpha):
        u_pod = pod.approximate_timespace(alpha, n_steps, dt)
        u_ref = reference_sol.ref_sol(pde["x"], t, q, c, alpha, L, 50)
        return rel_err(u_pod, u_ref)

    train_alpha = parameter_grid.generate_paramer_grid(*ALPHA_RANGE, N_TRAIN)[3]
    assert err_at(train_alpha) <= 10 * err_at(ALPHA_TEST) + 1e-12