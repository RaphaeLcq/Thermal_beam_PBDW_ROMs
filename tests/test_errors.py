
import numpy as np
import pytest

from utils.errors import (
    L2_err,
    L2_mass_err,
    spatiotemporal_L2_err,
    grid_err,
)


# ============================================================
# L2_err
# ============================================================

def test_L2_err_absolute():
    res = np.array([1., 2., 3.])
    ref = np.array([0., 0., 0.])
    weights = np.array([1., 1., 1.])

    err = L2_err(res, ref, weights)

    assert err == pytest.approx(np.sqrt(14.))


def test_L2_err_relative():
    res = np.array([2., 3.])
    ref = np.array([1., 1.])
    weights = np.array([1., 1.])

    err = L2_err(res, ref, weights, relative=True)

    expected = np.sqrt(5. / 2.)

    assert err == pytest.approx(expected)


def test_L2_err_identical_arrays():
    res = np.array([1., 2., 3.])

    err = L2_err(res, res, np.ones(3))

    assert err == pytest.approx(0.)


def test_L2_err_relative_null_reference():
    res = np.array([1., 2.])
    ref = np.zeros(2)

    with pytest.raises(ValueError, match="Relative error with null reference norm"):
        L2_err(res, ref, np.ones(2), relative=True)


# ============================================================
# L2_mass_err
# ============================================================

def test_L2_mass_err_absolute():
    res = np.array([2., 3.])
    ref = np.array([1., 1.])

    mass = np.array([
        [2., 0.],
        [0., 1.]
    ])

    err = L2_mass_err(res, ref, mass)

    expected = np.sqrt(6.)

    assert err == pytest.approx(expected)


def test_L2_mass_err_relative():
    res = np.array([2., 3.])
    ref = np.array([1., 1.])

    mass = np.eye(2)

    err = L2_mass_err(res, ref, mass, relative=True)

    expected = np.sqrt(5. / 2.)

    assert err == pytest.approx(expected)


def test_L2_mass_err_identical_arrays():
    res = np.array([1., 2., 3.])
    mass = np.eye(3)

    err = L2_mass_err(res, res, mass)

    assert err == pytest.approx(0.)


def test_L2_mass_err_relative_null_reference():
    res = np.array([1., 2.])
    ref = np.zeros(2)
    mass = np.eye(2)

    with pytest.raises(ValueError, match="Relative error with null reference norm"):
        L2_mass_err(res, ref, mass, relative=True)


# ============================================================
# spatiotemporal_L2_err
# ============================================================

def test_spatiotemporal_L2_err_absolute():
    res = np.array([
        [1., 0.],
        [0., 2.]
    ])

    ref = np.zeros_like(res)

    mass = np.eye(2)
    weights_t = np.array([1., 1.])

    err = spatiotemporal_L2_err(
        res, ref, mass, weights_t
    )

    expected = np.sqrt(5.)

    assert err == pytest.approx(expected)


def test_spatiotemporal_L2_err_relative():
    res = np.array([
        [2., 0.],
        [0., 3.]
    ])

    ref = np.array([
        [1., 0.],
        [0., 1.]
    ])

    mass = np.eye(2)
    weights_t = np.array([1., 1.])

    err = spatiotemporal_L2_err(
        res, ref, mass, weights_t, relative=True
    )

    expected = np.sqrt(5. / 2.)

    assert err == pytest.approx(expected)


def test_spatiotemporal_L2_err_identical_arrays():
    res = np.array([
        [1., 2.],
        [3., 4.]
    ])

    err = spatiotemporal_L2_err(
        res, res, np.eye(2), np.ones(2)
    )

    assert err == pytest.approx(0.)


def test_spatiotemporal_L2_err_relative_null_reference():
    res = np.ones((2, 2))
    ref = np.zeros((2, 2))

    with pytest.raises(
        ValueError,
        match="Relative error with null reference value"
    ):
        spatiotemporal_L2_err(
            res, ref, np.eye(2), np.ones(2), relative=True
        )


# ============================================================
# grid_err
# ============================================================

def test_grid_err_absolute():
    res = np.array([
        [1., 2.],
        [3., 4.]
    ])

    ref = np.array([
        [0., 1.],
        [1., 2.]
    ])

    err = grid_err(res, ref, np.eye(2))

    expected = np.array([
        [1., 1.],
        [4., 4.]
    ])

    np.testing.assert_allclose(err, expected)


def test_grid_err_identical_arrays():
    res = np.array([
        [1., 2.],
        [3., 4.]
    ])

    err = grid_err(res, res, np.eye(2))

    np.testing.assert_allclose(err, np.zeros_like(res))


def test_grid_err_relative_shape():
    res = np.array([
        [2., 3.],
        [4., 5.]
    ])

    ref = np.array([
        [1., 1.],
        [2., 2.]
    ])

    err = grid_err(res, ref, np.eye(2), relative=True)

    assert err.shape == res.shape
