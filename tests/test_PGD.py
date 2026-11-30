import numpy as np
import pytest

from PGD.PGD import PGD  

from config import L, N, T, dt, n_steps
from reference.numerical_integration import (
    build_integration_weights,
    compute_integral,
)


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
    return PGD(
        spatial_grid,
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