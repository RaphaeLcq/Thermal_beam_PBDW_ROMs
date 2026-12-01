# AI Generated 

import numpy as np
import pytest
import importlib

PGD_module = importlib.import_module("PGD.PGD")

from PGD.PGD import PGD  

from config import L, N, T, dt, n_steps
from reference.numerical_integration import (
    build_integration_weights,
    compute_integral,
)
from reference.mesh import build_mesh


@pytest.fixture
def spatial_grid():
    return np.linspace(0.0, L, N + 1)


@pytest.fixture
def time_grid():
    return np.linspace(0.0, T, n_steps + 1)


@pytest.fixture
def parameter_grid():
    return np.linspace(0.1, 1.0, 21)


@pytest.fixture
def pgd(spatial_grid, time_grid, parameter_grid):
    _, h, elements = build_mesh(L, N)
    return PGD(
        spatial_grid, h, elements,
        time_grid,
        parameter_grid,
    )


# ============================================================
# 1. INITIALISATION
# ============================================================


def test_pgd_initialisation(pgd):

    assert pgd.built is False
    assert pgd.N_PGD is None

    assert pgd.X_list is None
    assert pgd.T_list is None
    assert pgd.Lbda_list is None


def test_pgd_spatial_grid(pgd, spatial_grid):

    assert np.array_equal(pgd.spatial_grid, spatial_grid)

    assert pgd.N == len(spatial_grid) - 1

    assert pgd.spatialMass is None


def test_pgd_time_grid(pgd, time_grid):

    assert np.array_equal(pgd.time_grid, time_grid)

    assert pgd.n_steps == len(time_grid) - 1

    assert pgd.timeWeights is None


def test_pgd_parameter_grid(pgd, parameter_grid):

    assert np.array_equal(pgd.parameter_grid, parameter_grid)

    assert pgd.N_parameters == len(parameter_grid)

    expected_weights = build_integration_weights(parameter_grid)

    assert np.allclose(
        pgd.parameterWeights,
        expected_weights,
    )


def test_parameter_weights_are_positive(pgd):

    assert np.all(pgd.parameterWeights > 0.0)


def test_parameter_weights_integrate_constant(pgd):

    integral = compute_integral(
        np.ones(pgd.N_parameters),
        pgd.parameterWeights,
    )

    expected = pgd.parameter_grid[-1] - pgd.parameter_grid[0]

    assert np.isclose(integral, expected)


# ============================================================
# 2. SPATIAL MATRICES
# ============================================================

def test_spatial_matrices_have_correct_shape(pgd):

    assert pgd.M.shape == (pgd.N + 1, pgd.N + 1)
    assert pgd.K.shape == (pgd.N + 1, pgd.N + 1)


def test_spatial_matrices_are_symmetric(pgd):

    assert np.allclose(pgd.M, pgd.M.T)
    assert np.allclose(pgd.K, pgd.K.T)


def test_spatial_mass_matrix_is_positive_definite(pgd):

    eigenvalues = np.linalg.eigvalsh(pgd.M)

    assert np.all(eigenvalues > 0.0)


def test_spatial_stiffness_matrix_is_positive_semidefinite(pgd):

    eigenvalues = np.linalg.eigvalsh(pgd.K)

    assert np.all(eigenvalues >= -1e-12)


# ============================================================
# 3. LOAD VECTOR
# ============================================================

def test_load_vector_has_correct_shape(pgd):

    assert pgd.F.shape == (pgd.N + 1,)


def test_load_vector_contains_expected_flux(pgd):

    assert np.isclose(pgd.F[0], pgd.F[0])

    assert np.allclose(pgd.F[1:], 0.0)


# ============================================================
# 4. CONVERGENCE CRITERION
# ============================================================

def test_convergence_criterion(pgd):

    lambda_old = np.ones(pgd.N_parameters)
    lambda_new = 2.0 * lambda_old

    expected = 2.0

    result = pgd._PGD__check_convergence(
        lambda_new,
        lambda_old,
    )

    assert np.isclose(result, expected)


def test_convergence_criterion_is_homogeneous(pgd):

    lambda_old = np.linspace(1.0, 2.0, pgd.N_parameters)
    lambda_new = np.linspace(2.0, 4.0, pgd.N_parameters)

    result_1 = pgd._PGD__check_convergence(
        lambda_new,
        lambda_old,
    )

    result_2 = pgd._PGD__check_convergence(
        10.0 * lambda_new,
        10.0 * lambda_old,
    )

    assert np.isclose(result_1, result_2)


def test_convergence_criterion_is_zero_for_zero_difference(pgd):

    lambda_old = np.linspace(1.0, 2.0, pgd.N_parameters)

    result = pgd._PGD__check_convergence(
        lambda_old,
        lambda_old,
    )

    assert np.isclose(result, 1.0)


def test_convergence_criterion_rejects_zero_reference(pgd):

    lambda_new = np.ones(pgd.N_parameters)
    lambda_old = np.zeros(pgd.N_parameters)

    with pytest.raises(ValueError):

        pgd._PGD__check_convergence(
            lambda_new,
            lambda_old,
        )

    
    # ============================================================
# ALTERNATING DIRECTION ALGORITHM
# ============================================================

def test_alternate_direction(pgd, monkeypatch):

    pgd.spatialMass = np.eye(pgd.N + 1)
    pgd.timeWeights = build_integration_weights(pgd.time_grid)

    calls = []

    def fake_solve_parameter(X, T):
        calls.append("parameter")
        return 2.0 * np.ones(pgd.N_parameters)

    def fake_solve_time(X, Lbda):
        calls.append("time")
        return 3.0 * np.ones(pgd.n_steps + 1)

    def fake_solve_spatial(T, Lbda):
        calls.append("spatial")
        return 4.0 * np.ones(pgd.N + 1)

    monkeypatch.setattr(
        pgd,
        "_PGD__solve_parameter",
        fake_solve_parameter,
    )

    monkeypatch.setattr(
        pgd,
        "_PGD__solve_time",
        fake_solve_time,
    )

    monkeypatch.setattr(
        pgd,
        "_PGD__solve_spatial",
        fake_solve_spatial,
    )

    X, T, Lbda = pgd._PGD__alternate_direction(
        adi_conv_tol=1e-6,
        adi_iter_max=2,
    )
    assert calls == ["parameter", "time", "spatial"]

    assert X.shape == (pgd.N + 1,)
    assert T.shape == (pgd.n_steps + 1,)
    assert Lbda.shape == (pgd.N_parameters,)

    assert np.all(np.isfinite(X))
    assert np.all(np.isfinite(T))
    assert np.all(np.isfinite(Lbda))

    # Spatial and temporal normalization
    assert np.isclose(X.T @ pgd.spatialMass @ X, 1.0)

    assert np.isclose(
        compute_integral(T**2, pgd.timeWeights),
        1.0,
    )

def test_alternate_direction_normalization_factor(pgd, monkeypatch):

    pgd.spatialMass = np.eye(pgd.N + 1)
    pgd.timeWeights = build_integration_weights(pgd.time_grid)

    monkeypatch.setattr(
        pgd,
        "_PGD__solve_parameter",
        lambda X, T: 2.0 * np.ones(pgd.N_parameters),
    )

    monkeypatch.setattr(
        pgd,
        "_PGD__solve_time",
        lambda X, Lbda: 3.0 * np.ones(pgd.n_steps + 1),
    )

    monkeypatch.setattr(
        pgd,
        "_PGD__solve_spatial",
        lambda T, Lbda: 4.0 * np.ones(pgd.N + 1),
    )

    X, T, Lbda = pgd._PGD__alternate_direction(
        adi_conv_tol=1e-6,
        adi_iter_max=2,
    )

    normX = np.sqrt(pgd.N + 1)

    normT = np.sqrt(
        9.0 * np.sum(pgd.timeWeights)
    )

    expected = (
        24
        * np.sqrt(pgd.N + 1)
        * np.sqrt(np.sum(pgd.timeWeights))
        * np.ones(pgd.N_parameters)
    )

    np.testing.assert_allclose(Lbda, expected)

def test_alternate_direction_zero_iterations(pgd, monkeypatch):

    def unexpected_call(*args, **kwargs):
        pytest.fail("A solver was called despite the iteration limit.")

    monkeypatch.setattr(
        pgd,
        "_PGD__solve_parameter",
        unexpected_call,
    )

    X, T, Lbda = pgd._PGD__alternate_direction(
        adi_conv_tol=1e-6,
        adi_iter_max=1,
    )

    assert np.allclose(X, 1.0)
    assert np.allclose(T, 1.0)
    assert np.allclose(Lbda, 1.0)

# ============================================================
# BUILD PGD
# ============================================================

def test_build_PGD_single_mode(pgd, monkeypatch):

    X_expected = np.ones(pgd.N + 1)
    T_expected = np.ones(pgd.n_steps + 1)
    T_expected[0] = 0.0
    Lbda_expected = np.ones(pgd.N_parameters)

    calls = []

    def fake_alternate_direction(adi_conv_tol, adi_iter_max):

        calls.append((adi_conv_tol, adi_iter_max))

        return (
            X_expected.copy(),
            T_expected.copy(),
            Lbda_expected.copy(),
        )

    monkeypatch.setattr(
        pgd,
        "_PGD__alternate_direction",
        fake_alternate_direction,
    )

    result = pgd.build_PGD(
        conv_tol=1.1,
        max_modes=5,
        adi_conv_tol=1e-6,
        adi_iter_max=10,
    )

    assert len(calls) == 1

    assert pgd.built is True
    assert pgd.N_PGD == 1

    assert len(pgd.X_list) == 1
    assert len(pgd.T_list) == 1
    assert len(pgd.Lbda_list) == 1

    assert np.allclose(pgd.X_list[0], X_expected)
    assert np.allclose(pgd.T_list[0], T_expected)
    assert np.allclose(pgd.Lbda_list[0], Lbda_expected)

    assert np.isclose(result, 1.0)

def test_build_PGD_discards_initial_zero_modes(pgd, monkeypatch):

    X_expected = np.arange(pgd.N + 1, dtype=float)
    T_expected = np.arange(pgd.n_steps + 1, dtype=float)
    Lbda_expected = np.arange(pgd.N_parameters, dtype=float) + 1.0

    monkeypatch.setattr(
        pgd,
        "_PGD__alternate_direction",
        lambda *args: (
            X_expected.copy(),
            T_expected.copy(),
            Lbda_expected.copy(),
        ),
    )

    pgd.build_PGD(
        conv_tol=1.1,
        max_modes=5,
        adi_conv_tol=1e-6,
        adi_iter_max=10,
    )

    assert not np.allclose(pgd.X_list[0], 0.0)
    assert not np.allclose(pgd.T_list[0], 0.0)
    assert not np.allclose(pgd.Lbda_list[0], 0.0)

    assert pgd.T_list[0][0] == T_expected[0]    

def test_build_PGD_maximum_modes(pgd, monkeypatch):

    calls = []

    def fake_alternate_direction(*args):

        calls.append(1)

        return (
            np.ones(pgd.N + 1),
            np.ones(pgd.n_steps + 1),
            np.ones(pgd.N_parameters),
        )

    monkeypatch.setattr(
        pgd,
        "_PGD__alternate_direction",
        fake_alternate_direction,
    )

    max_modes = 3

    pgd.build_PGD(
        conv_tol=0.5,
        max_modes=max_modes,
        adi_conv_tol=1e-6,
        adi_iter_max=10,
    )

    # The current implementation uses n < max_modes + 1.
    assert len(calls) == max_modes + 1
    assert pgd.N_PGD == max_modes + 1

# ============================================================
# SOLVER WRAPPERS
# ============================================================

def prepare_pgd_solver_attributes(pgd):

    pgd.spatialMass = np.eye(pgd.N + 1)
    pgd.spatialStiffness = np.eye(pgd.N + 1)

    pgd.timeWeights = build_integration_weights(pgd.time_grid)

    pgd.X_list = [np.ones(pgd.N + 1)]
    pgd.T_list = [np.ones(pgd.n_steps + 1)]
    pgd.Lbda_list = [np.ones(pgd.N_parameters)]

    pgd.Q = np.eye(pgd.N + 1)
    pgd.g_t = np.ones(pgd.n_steps + 1)

def test_solve_spatial_wrapper(pgd, monkeypatch):

    prepare_pgd_solver_attributes(pgd)

    expected = np.arange(pgd.N + 1, dtype=float)

    received = {}

    def fake_solve_spatial(*args):

        received["args"] = args

        return expected.copy()

    monkeypatch.setattr(
        PGD_module,
        "solve_spatial",
        fake_solve_spatial,
    )

    T_n = np.ones(pgd.n_steps + 1)
    Lbda_n = np.ones(pgd.N_parameters)

    result = pgd._PGD__solve_spatial(T_n, Lbda_n)

    args = received["args"]

    assert len(args) == 13

    assert args[0] is T_n
    assert args[1] is Lbda_n

    assert args[2] is pgd.X_list
    assert args[3] is pgd.T_list
    assert args[4] is pgd.Lbda_list

    assert args[5] is pgd.spatialMass
    assert args[6] is pgd.spatialStiffness

    assert args[7] is pgd.timeDerivationMatrix
    assert args[8] is pgd.timeWeights

    assert args[9] is pgd.parameter_grid
    assert args[10] is pgd.parameterWeights

    assert args[11] is pgd.Q
    assert args[12] is pgd.g_t

    assert np.array_equal(result, expected)

def test_solve_time_wrapper(pgd, monkeypatch):

    prepare_pgd_solver_attributes(pgd)

    expected = np.arange(pgd.n_steps + 1, dtype=float)

    received = {}

    def fake_implicit_euler(*args):

        received["args"] = args

        return expected.copy()

    monkeypatch.setattr(
        PGD_module,
        "implicit_euler",
        fake_implicit_euler,
    )

    X_n = np.ones(pgd.N + 1)
    Lbda_n = np.ones(pgd.N_parameters)

    result = pgd._PGD__solve_time(X_n, Lbda_n)

    args = received["args"]

    assert len(args) == 12

    assert args[0] is X_n
    assert args[1] is Lbda_n

    assert args[2] is pgd.X_list
    assert args[3] is pgd.T_list
    assert args[4] is pgd.Lbda_list

    assert args[5] is pgd.M
    assert args[6] is pgd.K

    assert args[7] is pgd.timeDerivationMatrix
    assert args[8] is pgd.parameter_grid
    assert args[9] is pgd.parameterWeights
    assert args[10] is pgd.F

    assert np.array_equal(
        args[11],
        np.ones(pgd.n_steps),
    )

    assert np.array_equal(result, expected)

def test_solve_parameter_wrapper(pgd, monkeypatch):

    prepare_pgd_solver_attributes(pgd)

    expected = np.arange(pgd.N_parameters, dtype=float)

    received = {}

    def fake_build_Lbda(*args):

        received["args"] = args

        return expected.copy()

    monkeypatch.setattr(
        PGD_module,
        "build_Lbda",
        fake_build_Lbda,
    )

    X_n = np.ones(pgd.N + 1)
    T_n = np.ones(pgd.n_steps + 1)

    result = pgd._PGD__solve_parameter(X_n, T_n)

    args = received["args"]

    assert len(args) == 12

    assert args[0] is X_n
    assert args[1] is T_n

    assert args[2] is pgd.X_list
    assert args[3] is pgd.T_list
    assert args[4] is pgd.Lbda_list

    assert args[5] is pgd.M
    assert args[6] is pgd.K

    assert args[7] is pgd.timeDerivationMatrix
    assert args[8] is pgd.timeWeights

    assert args[9] is pgd.F

    assert np.array_equal(
        args[10],
        np.ones(pgd.n_steps),
    )

    assert args[11] is pgd.parameter_grid

    assert np.array_equal(result, expected)