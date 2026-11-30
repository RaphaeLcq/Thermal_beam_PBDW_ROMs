
import numpy as np
import pytest

from reference.numerical_integration import (
    build_integration_weights,
    compute_integral,
    normalize_weights,
    normalize_mass
)


# ============================================================
# 1. Integration weights
# ============================================================

def test_integration_weights_shape():
    t = np.linspace(0.0, 1.0, 11)

    w = build_integration_weights(t)

    assert w.shape == t.shape


def test_integration_weights_uniform_grid():
    T = 1.0
    N = 10
    t = np.linspace(0.0, T, N + 1)

    w = build_integration_weights(t)

    expected = np.full(N + 1, T / N)
    expected[0] /= 2
    expected[-1] /= 2

    assert np.allclose(w, expected)


def test_integration_weights_nonuniform_grid():
    t = np.array([0.0, 0.2, 0.5, 1.0])

    w = build_integration_weights(t)

    expected = np.array([0.1, 0.25, 0.4, 0.25])

    assert np.allclose(w, expected)


def test_integration_weights_sum():
    T = 2.5
    t = np.linspace(0.0, T, 21)

    w = build_integration_weights(t)

    # Trapezoidal weights must sum to the integration interval.
    assert np.isclose(np.sum(w), T)


def test_integration_weights_positive():
    t = np.linspace(0.0, 1.0, 11)

    w = build_integration_weights(t)

    assert np.all(w > 0)


# ============================================================
# 2. Numerical integration
# ============================================================

def test_compute_integral_constant():
    t = np.linspace(0.0, 2.0, 21)
    w = build_integration_weights(t)

    f = np.full(len(t), 3.0)

    result = compute_integral(f, w)

    # Integral of a constant function: 3 * 2 = 6.
    assert np.isclose(result, 6.0)


def test_compute_integral_linear():
    t = np.linspace(0.0, 2.0, 21)
    w = build_integration_weights(t)

    f = 2.0 * t + 1.0

    result = compute_integral(f, w)

    # Trapezoidal rule is exact for linear functions.
    expected = 6.0

    assert np.isclose(result, expected)


def test_compute_integral_quadratic():
    t = np.linspace(0.0, 1.0, 1001)
    w = build_integration_weights(t)

    f = t**2

    result = compute_integral(f, w)

    # Analytical integral = 1/3.
    expected = 1.0 / 3.0

    assert np.isclose(result, expected, atol=1e-6)


# ============================================================
# 3. Normalization with integration weights
# ============================================================

def test_normalize_weights_unit_norm():
    t = np.linspace(0.0, 1.0, 101)
    w = build_integration_weights(t)

    f = np.sin(np.pi * t)

    normalized_f, norm = normalize_weights(f, w)

    computed_norm = np.sqrt(compute_integral(normalized_f**2, w))

    assert np.isclose(computed_norm, 1.0)


def test_normalize_weights_returned_norm():
    t = np.linspace(0.0, 1.0, 101)
    w = build_integration_weights(t)

    f = np.sin(np.pi * t)

    normalized_f, norm = normalize_weights(f, w)

    expected_norm = np.sqrt(compute_integral(f**2, w))

    assert np.isclose(norm, expected_norm)


def test_normalize_weights_consistency():
    t = np.linspace(0.0, 1.0, 101)
    w = build_integration_weights(t)

    f = np.sin(np.pi * t)

    normalized_f, norm = normalize_weights(f, w)

    assert np.allclose(normalized_f * norm, f)


def test_normalize_weights_input_unchanged():
    t = np.linspace(0.0, 1.0, 101)
    w = build_integration_weights(t)

    f = np.sin(np.pi * t)
    f_original = f.copy()

    normalize_weights(f, w)

    assert np.array_equal(f, f_original)


# ============================================================
# 4. Normalization with mass matrix
# ============================================================

def test_normalize_mass_unit_norm():
    N = 10
    h = 1.0 / N

    M = np.zeros((N + 1, N + 1))

    for i in range(N):
        M[i:i+2, i:i+2] += h / 6 * np.array([
            [2, 1],
            [1, 2]
        ])

    f = np.sin(np.linspace(0.0, np.pi, N + 1))

    normalized_f, norm = normalize_mass(f, M)

    computed_norm = np.sqrt(normalized_f.T @ M @ normalized_f)

    assert np.isclose(computed_norm, 1.0)


def test_normalize_mass_returned_norm():
    N = 10
    M = np.eye(N + 1)

    f = np.arange(1, N + 2, dtype=float)

    normalized_f, norm = normalize_mass(f, M)

    expected_norm = np.sqrt(f.T @ M @ f)

    assert np.isclose(norm, expected_norm)


def test_normalize_mass_consistency():
    N = 10
    M = np.eye(N + 1)

    f = np.arange(1, N + 2, dtype=float)

    normalized_f, norm = normalize_mass(f, M)

    assert np.allclose(normalized_f * norm, f)


def test_normalize_mass_input_unchanged():
    N = 10
    M = np.eye(N + 1)

    f = np.arange(1, N + 2, dtype=float)
    f_original = f.copy()

    normalize_mass(f, M)

    assert np.array_equal(f, f_original)


# ============================================================
# 5. Zero-norm cases
# ============================================================

def test_normalize_weights_zero_function():
    t = np.linspace(0.0, 1.0, 11)
    w = build_integration_weights(t)

    f = np.zeros(len(t))

    with pytest.raises((ValueError, ZeroDivisionError)):
        normalize_weights(f, w)


def test_normalize_mass_zero_function():
    N = 10
    M = np.eye(N + 1)

    f = np.zeros(N + 1)

    with pytest.raises((ValueError, ZeroDivisionError)):
        normalize_mass(f, M)
