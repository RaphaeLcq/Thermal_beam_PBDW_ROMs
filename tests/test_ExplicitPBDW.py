import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import pytest
from types import SimpleNamespace

from PBDW.PBDW import ExplicitPBDW


@pytest.fixture
def pgd():
    """Synthetic orthonormalized PGD with two spatial modes."""

    return SimpleNamespace(
        M=np.eye(3),
        X_list=[
            np.array([1., 0., 0.]),
            np.array([0., 1., 0.]),
        ],
        T_list=[
            np.array([1., 1.]),
            np.array([1., 1.]),
        ],
        Lbda_list=[
            np.array([1., 2.]),
            np.array([0.5, 1.]),
        ],
        R=np.eye(2),
    )


@pytest.fixture
def sensors():
    """Three independent measurement functionals."""

    return np.array([
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
    ])


@pytest.fixture
def pbdw(pgd, sensors):
    return ExplicitPBDW(
        PGD=pgd,
        M_sensors=2,
        sensors=sensors,
    )


# ============================================================
# Initialization
# ============================================================

def test_initialization(pbdw, pgd):

    assert pbdw.innerProduct.shape == (3, 3)
    assert pbdw.Z.shape == (2, 3)
    assert pbdw.G.shape == (2, 2)
    assert pbdw.Q.shape == (3, 3)

    np.testing.assert_allclose(pbdw.Z, pgd.X_list)
    np.testing.assert_allclose(pbdw.G, np.eye(2))
    np.testing.assert_allclose(pbdw.Q, np.eye(3))


def test_initialization_custom_inner_product(pgd, sensors):

    H = np.diag([2., 3., 4.])

    model = ExplicitPBDW(
        PGD=pgd,
        M_sensors=2,
        sensors=sensors,
        innerProduct=H,
    )

    np.testing.assert_allclose(model.innerProduct, H)

    expected_Q = np.linalg.solve(H, sensors.T)

    np.testing.assert_allclose(model.Q, expected_Q)


# ============================================================
# Sensor selection
# ============================================================

def test_build_selects_stable_sensors(pbdw):

    chosen, betas, errors = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    assert len(chosen) == 2
    assert len(set(chosen)) == 2

    assert len(betas) >= 1
    assert betas[-1] >= 0.9

    assert len(errors) == 0

    assert pbdw.chosen == chosen


def test_build_selects_independent_sensors(pbdw):

    chosen, _, _ = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    selected = pbdw.sensors[chosen]

    assert np.linalg.matrix_rank(selected) == 2


def test_build_fails_when_stability_cannot_be_reached(pgd):

    sensors = np.array([
        [1., 0., 0.],
    ])

    model = ExplicitPBDW(
        PGD=pgd,
        M_sensors=1,
        sensors=sensors,
    )

    with pytest.raises(RuntimeError, match="Stability stage failed"):
        model.build(M_max=1, tol_stab=0.9)


def test_build_does_not_select_duplicate_sensors(pbdw):

    chosen, _, _ = pbdw.build(
        M_max=3,
        tol_stab=0.9,
    )

    assert len(chosen) == len(set(chosen))
    assert len(chosen) <= pbdw.sensors.shape[0]

def test_approximation_greedy_requires_initial_sensor(pbdw):

    with pytest.raises(
        ValueError,
        match="chosen.*at least one initial sensor",
    ):
        pbdw._ExplicitPBDW__approximation_greedy(
            chosen=[],
            M_max=2,
        )

def test_approximation_greedy_stops_when_only_duplicates_remain(pgd):

    sensors = np.array([
        [1., 0., 0.],
        [1., 0., 0.],
        [1., 0., 0.],
    ])

    model = ExplicitPBDW(
        PGD=pgd,
        M_sensors=2,
        sensors=sensors,
    )

    chosen, history = model._ExplicitPBDW__approximation_greedy(
        chosen=[0],
        M_max=3,
    )

    assert chosen == [0]
    assert history == []

def test_argmax_fails_when_no_sensor_sees_function(pbdw):

    func = np.zeros(3)

    with pytest.raises(
        RuntimeError,
        match="No remaining sensor sees this function",
    ):
        pbdw._argmax(func, [])
# ============================================================
# Measurements
# ============================================================

def test_observe(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    u = np.array([2., 3., 4.])

    y = pbdw.observe(u)

    expected = pbdw.sensors[pbdw.chosen] @ u

    np.testing.assert_allclose(y, expected)


def test_observe_before_build_fails(pbdw):

    u = np.array([1., 2., 3.])

    assert pbdw.chosen == []

    y = pbdw.observe(u)

    assert y.size == 0


# ============================================================
# Reconstruction
# ============================================================

def test_reconstruct_recovers_exact_background(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    # Parameter index 1, time index 0:
    # u_N = 2 * [1,0,0] + 1 * [0,1,0]

    y = np.array([2., 1.])

    background, correction, j = pbdw.reconstruct(
        time_index=0,
        y=y,
    )

    expected = np.array([2., 1., 0.])

    np.testing.assert_allclose(background, expected)
    np.testing.assert_allclose(correction, np.zeros(3))

    assert j == 1


def test_reconstruct_identifies_parameter(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    # Generate measurements corresponding to parameter index 0.

    true_parameter_index = 0

    background = np.array([1., 0.5, 0.])

    y = pbdw.sensors[pbdw.chosen] @ background

    _, _, j = pbdw.reconstruct(
        time_index=1,
        y=y,
    )

    assert j == true_parameter_index


def test_reconstruct_with_positive_regularization(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    y = np.array([2.1, 1.1])

    background, correction, j = pbdw.reconstruct(
        time_index=0,
        y=y,
        xi=1e-6,
    )

    assert background.shape == (3,)
    assert correction.shape == (3,)
    assert j in [0, 1]

    assert np.all(np.isfinite(background))
    assert np.all(np.isfinite(correction))


# ============================================================
# Reconstruction validation
# ============================================================

def test_reconstruct_before_build_fails(pbdw):

    with pytest.raises(
        RuntimeError,
        match="Build the sensor selection"
    ):
        pbdw.reconstruct(
            time_index=0,
            y=np.array([1., 2.]),
        )


def test_reconstruct_negative_regularization_fails(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    with pytest.raises(ValueError, match="xi must be non-negative"):

        pbdw.reconstruct(
            time_index=0,
            y=np.array([1., 2.]),
            xi=-1.,
        )


def test_reconstruct_invalid_time_index_fails(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    with pytest.raises(IndexError, match="Invalid time_index"):

        pbdw.reconstruct(
            time_index=10,
            y=np.array([1., 2.]),
        )


def test_reconstruct_invalid_measurement_size_fails(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    with pytest.raises(
        ValueError,
        match="one measurement per selected sensor"
    ):
        pbdw.reconstruct(
            time_index=0,
            y=np.array([1.]),
        )

def test_reconstruct_fails_when_parameter_identification_is_non_finite(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    # Introduce a non-finite PGD parameter coefficient.
    pbdw.PGD.Lbda_list[0][0] = np.nan

    with pytest.raises(
        RuntimeError,
        match="Parameter identification failed",
    ):
        pbdw.reconstruct(
            time_index=0,
            y=np.array([1., 2.]),
        )

def test_reconstruct_negative_regularization_fails(pbdw):

    pbdw.build(M_max=2, tol_stab=0.9)

    with pytest.raises(
        ValueError,
        match="xi must be finite and non-negative",
    ):
        pbdw.reconstruct(
            time_index=0,
            y=np.array([1., 2.]),
            xi=-1.,
        )
        
@pytest.mark.parametrize(
    "y",
    [
        np.array([np.nan, 1.]),
        np.array([np.inf, 1.]),
        np.array([-np.inf, 1.]),
    ],
)
def test_reconstruct_rejects_non_finite_measurements(pbdw, y):

    pbdw.build(M_max=2, tol_stab=0.9)

    with pytest.raises(
        ValueError,
        match="y must contain only finite values",
    ):
        pbdw.reconstruct(
            time_index=0,
            y=y,
        )