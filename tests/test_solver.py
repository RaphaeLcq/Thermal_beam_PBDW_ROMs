# AI Generated

import numpy as np
import pytest

from reference.solver import implicit_euler


# ============================================================
# 1. Initial condition and output dimensions
# ============================================================

def test_initial_condition():
    N = 10
    n_steps = 20

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.ones(N + 1)

    u_t = implicit_euler(M, K, N, f, 0.01, n_steps, 1.0)

    assert np.allclose(u_t[0], 0.0)


def test_solution_shape():
    N = 10
    n_steps = 20

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.ones(N + 1)

    u_t = implicit_euler(M, K, N, f, 0.01, n_steps, 1.0)

    assert u_t.shape == (n_steps + 1, N + 1)


# ============================================================
# 2. Boundary conditions
# ============================================================

def test_dirichlet_boundary_condition():
    N = 10
    n_steps = 20

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.ones(N + 1)

    u_t = implicit_euler(M, K, N, f, 0.01, n_steps, 1.0)

    assert np.allclose(u_t[:, -1], 0.0)


# ============================================================
# 3. Implicit Euler recurrence
# ============================================================

def test_implicit_euler_recurrence():
    N = 5
    n_steps = 10
    dt = 0.1
    alpha = 2.0

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.ones(N + 1)

    u_t = implicit_euler(M, K, N, f, dt, n_steps, alpha)

    expected = np.zeros((n_steps + 1, N + 1))

    for n in range(1, n_steps + 1):
        expected[n, :N] = (
            expected[n - 1, :N] + dt
        ) / (1 + dt * alpha)

    assert np.allclose(u_t, expected)


# ============================================================
# 4. Zero-load preservation
# ============================================================

def test_zero_load():
    N = 10
    n_steps = 20

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.zeros(N + 1)

    u_t = implicit_euler(M, K, N, f, 0.01, n_steps, 1.0)

    assert np.allclose(u_t, 0.0)


# ============================================================
# 5. Parameter consistency
# ============================================================

def test_zero_diffusivity():
    N = 5
    n_steps = 10
    dt = 0.1

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.ones(N + 1)

    u_t = implicit_euler(M, K, N, f, dt, n_steps, 0.0)

    expected = np.zeros((n_steps + 1, N + 1))

    for n in range(1, n_steps + 1):
        expected[n, :N] = expected[n - 1, :N] + dt

    assert np.allclose(u_t, expected)


def test_diffusivity_effect():
    N = 5
    n_steps = 10
    dt = 0.1

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.ones(N + 1)

    u_low = implicit_euler(M, K, N, f, dt, n_steps, 0.5)
    u_high = implicit_euler(M, K, N, f, dt, n_steps, 5.0)

    assert np.all(u_high[-1, :N] < u_low[-1, :N])


# ============================================================
# 6. Single time step
# ============================================================

def test_single_time_step():
    N = 5
    dt = 0.1
    alpha = 2.0

    M = np.eye(N + 1)
    K = np.eye(N + 1)
    f = np.ones(N + 1)

    u_t = implicit_euler(M, K, N, f, dt, 1, alpha)

    expected = np.zeros(N + 1)
    expected[:N] = dt / (1 + dt * alpha)

    assert np.allclose(u_t[-1], expected)
