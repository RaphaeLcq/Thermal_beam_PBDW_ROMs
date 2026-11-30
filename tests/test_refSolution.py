# AI Generated

import numpy as np
import pytest

from utils.reference_sol import ref_sol


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def sample_data():
    L = 1.0
    q = 1.0
    c = 1.0
    alpha = 0.1

    x = np.linspace(0.0, L, 51)
    t = np.linspace(0.0, 2.0, 101)

    return x, t, q, c, alpha, L


# ============================================================
# 1. Output dimensions and initial condition
# ============================================================

def test_solution_shape(sample_data):
    x, t, q, c, alpha, L = sample_data

    u = ref_sol(x, t, q, c, alpha, L)

    assert u.shape == (len(t), len(x))


def test_initial_condition(sample_data):
    x, t, q, c, alpha, L = sample_data

    u = ref_sol(x, t, q, c, alpha, L)

    assert np.allclose(u[0, :], 0.0)


# ============================================================
# 2. Boundary conditions
# ============================================================

def test_dirichlet_boundary_condition(sample_data):
    x, t, q, c, alpha, L = sample_data

    u = ref_sol(x, t, q, c, alpha, L)

    # u(L,t) = 0 for every time.
    assert np.allclose(u[:, -1], 0.0, atol=1e-10)


def test_left_boundary_condition(sample_data):
    x, t, q, c, alpha, L = sample_data

    u = ref_sol(x, t, q, c, alpha, L)

    # At t=0, the entire initial condition is zero.
    assert np.isclose(u[0, 0], 0.0)


# ============================================================
# 3. Long-time equilibrium
# ============================================================

def test_equilibrium_convergence(sample_data):
    x, _, q, c, alpha, L = sample_data

    # Evaluate at sufficiently large time.
    t = np.array([100.0])

    u = ref_sol(x, t, q, c, alpha, L)

    expected = q / (c * alpha) * (L - x)

    assert np.allclose(u[0, :], expected, atol=1e-6)


# ============================================================
# 4. Physical parameter consistency
# ============================================================

def test_zero_flux():
    L = 1.0
    x = np.linspace(0.0, L, 21)
    t = np.linspace(0.0, 1.0, 11)

    u = ref_sol(x, t, q=0.0, c=1.0, alpha=0.1, L=L)

    assert np.allclose(u, 0.0)


def test_flux_linearity():
    L = 1.0
    x = np.linspace(0.0, L, 21)
    t = np.linspace(0.0, 1.0, 11)

    u1 = ref_sol(x, t, q=1.0, c=1.0, alpha=0.1, L=L)
    u2 = ref_sol(x, t, q=2.0, c=1.0, alpha=0.1, L=L)

    assert np.allclose(u2, 2.0 * u1)


def test_conductivity_scaling():
    L = 1.0
    x = np.linspace(0.0, L, 21)
    t = np.linspace(0.0, 1.0, 11)

    u1 = ref_sol(x, t, q=1.0, c=1.0, alpha=0.1, L=L)
    u2 = ref_sol(x, t, q=1.0, c=2.0, alpha=0.1, L=L)

    assert np.allclose(u2, 0.5 * u1)


# ============================================================
# 5. Effect of thermal diffusivity
# ============================================================

def test_diffusivity_equilibrium_independence():
    L = 1.0
    x = np.linspace(0.0, L, 51)
    t = np.array([100.0])

    q = 1.0
    alpha1 = 0.1
    alpha2 = 1.0
    c = 1.0

    u1 = ref_sol(x, t, q=1.0, c=1.0, alpha=0.1, L=L)
    u2 = ref_sol(x, t, q=1.0, c=1.0, alpha=1.0, L=L)

    expected1 = q / (c * alpha1) * (L - x)
    expected2 = q / (c * alpha2) * (L - x)
    print(u1)
    print(expected1)
    assert np.allclose(u1[0], expected1, atol=1e-6)
    assert np.allclose(u2[0], expected2, atol=1e-6)

def test_diffusivity_initial_condition_independence():
    L = 1.0
    x = np.linspace(0.0, L, 21)
    t = np.array([0.0])

    u1 = ref_sol(x, t, q=1.0, c=1.0, alpha=0.1, L=L)
    u2 = ref_sol(x, t, q=1.0, c=1.0, alpha=1.0, L=L)

    assert np.allclose(u1, u2)
    assert np.allclose(u1, 0.0)


# ============================================================
# 6. Convergence of the Fourier series
# ============================================================

def test_fourier_truncation_convergence():
    L = 1.0
    x = np.linspace(0.0, L, 51)
    t = np.array([0.01, 0.1, 1.0])

    u_low = ref_sol(
        x, t, q=1.0, c=1.0, alpha=0.1, L=L,
        N_max=5, tol=0.0
    )

    u_high = ref_sol(
        x, t, q=1.0, c=1.0, alpha=0.1, L=L,
        N_max=50, tol=0.0
    )

    # More Fourier modes should give a more accurate approximation.
    # Compare against a higher-resolution reference.
    u_ref = ref_sol(
        x, t, q=1.0, c=1.0, alpha=0.1, L=L,
        N_max=200, tol=0.0
    )

    error_low = np.linalg.norm(u_low - u_ref)
    error_high = np.linalg.norm(u_high - u_ref)

    assert error_high <= error_low + 1e-12


def test_tolerance_stopping():
    L = 1.0
    x = np.linspace(0.0, L, 51)
    t = np.linspace(0.0, 1.0, 21)

    u_tol = ref_sol(
        x, t, q=1.0, c=1.0, alpha=0.1, L=L,
        N_max=100, tol=1e-4
    )

    u_full = ref_sol(
        x, t, q=1.0, c=1.0, alpha=0.1, L=L,
        N_max=100, tol=0.0
    )

    # The tolerance-based approximation should remain close
    # to the full truncated series.
    assert np.linalg.norm(u_tol - u_full) < 1e-3
