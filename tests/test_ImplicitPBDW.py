import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import pytest

from POD.POD import POD
from PBDW.PBDW import ImplicitPBDW


@pytest.fixture
def pod():

    snapshots = np.array([
        [1., 0., 1., 2.],
        [0., 1., 1., -1.],
        [0., 0., 0., 0.],
    ])

    model = POD()
    model.build_POD(snapshots, tol=0.)

    return model


@pytest.fixture
def pbdw(pod):

    # POD spatial modes are used as background functions.
    Z = pod.basis.T

    # Each sensor measures one POD coordinate.
    sensors = pod.basis.T

    return ImplicitPBDW(
        innerProduct=np.eye(pod.basis.shape[0]),
        Z_N=Z,
        sensors=sensors,
    )


# ============================================================
# POD basis
# ============================================================

def test_pod_basis_is_built(pod):

    assert pod.built
    assert pod.N_POD == 2

    assert pod.basis.shape == (3, 2)


def test_pod_basis_is_orthonormal(pod):

    np.testing.assert_allclose(
        pod.basis.T @ pod.basis,
        np.eye(pod.N_POD),
        atol=1e-12,
    )


# ============================================================
# Initialization
# ============================================================

def test_initialization(pbdw, pod):

    assert pbdw.Z.shape == (pod.N_POD, 3)
    assert pbdw.G.shape == (pod.N_POD, pod.N_POD)

    np.testing.assert_allclose(
        pbdw.G,
        np.eye(pod.N_POD),
        atol=1e-12,
    )


def test_riesz_representers(pbdw):

    chosen, Q, _, _ = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    expected = np.linalg.solve(
        pbdw.innerProduct,
        pbdw.sensors[chosen].T,
    )

    np.testing.assert_allclose(
        pbdw.factor[0] @ pbdw.factor[0].T,
        pbdw.innerProduct,
    )

    np.testing.assert_allclose(Q, expected)

# ============================================================
# Sensor selection
# ============================================================

def test_build_selects_stable_sensors(pbdw):

    chosen, Q, betas, errors = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    assert len(chosen) == 2
    assert len(set(chosen)) == 2

    assert Q.shape == (3, 2)

    assert len(betas) >= 1
    assert betas[-1] >= 0.9

    assert len(errors) == 0


def test_build_selects_independent_sensors(pbdw):

    chosen, Q, _, _ = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    assert np.linalg.matrix_rank(Q) == 2

    selected = pbdw.sensors[chosen]

    assert np.linalg.matrix_rank(selected) == 2


def test_build_fails_when_stability_cannot_be_reached():

    Z = np.array([
        [1., 0., 0.],
        [0., 1., 0.],
    ])

    sensors = np.array([
        [1., 0., 0.],
    ])

    model = ImplicitPBDW(
        innerProduct=np.eye(3),
        Z_N=Z,
        sensors=sensors,
    )

    with pytest.raises(RuntimeError, match="Stability stage failed"):
        model.build(M_max=1, tol_stab=0.9)



def test_argmax_fails_when_no_sensor_sees_function(pbdw):

    func = np.zeros(pbdw.sensors.shape[1])

    with pytest.raises(
        RuntimeError,
        match="No remaining sensor sees this function",
    ):
        pbdw._argmax(func, [])

def test_approximation_greedy_stops_when_only_duplicates_remain():

    sensors = np.array([
        [1., 0., 0.],
        [1., 0., 0.],
        [1., 0., 0.],
    ])

    model = ImplicitPBDW(
        innerProduct=np.eye(3),
        Z_N=np.array([
            [1., 0., 0.],
        ]),
        sensors=sensors,
    )

    chosen = [0]
    Q = np.array([[1.], [0.], [0.]])

    chosen_new, Q_new, history = (
        model._ImplicitPBDW__approximation_greedy(
            Q,
            chosen,
            M_max=3,
        )
    )

    assert chosen_new == [0]
    np.testing.assert_allclose(Q_new, Q)
    assert history == []

def test_approximation_greedy_adds_independent_sensors():

    sensors = np.eye(3)

    model = ImplicitPBDW(
        innerProduct=np.eye(3),
        Z_N=np.array([
            [1., 0., 0.],
        ]),
        sensors=sensors,
    )

    chosen = [0]
    Q = np.array([[1.], [0.], [0.]])

    chosen_new, Q_new, history = (
        model._ImplicitPBDW__approximation_greedy(
            Q,
            chosen,
            M_max=3,
        )
    )

    assert chosen_new == [0, 1, 2]
    assert Q_new.shape == (3, 3)
    assert len(history) == 2

    np.testing.assert_allclose(Q_new, np.eye(3))
    np.testing.assert_allclose(history, [np.sqrt(2.), np.sqrt(2.)])
    
# ============================================================
# Saddle-point reconstruction
# ============================================================

def test_reconstruct_exact_background(pbdw):

    chosen, Q, _, _ = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    z = np.array([3., -2.])

    # Exact measurements of the POD background.
    background = pbdw.Z.T @ z
    y = pbdw.sensors[chosen] @ background

    reconstructed, correction = pbdw.reconstruct(
        y=y,
        Q=Q,
        chosen=chosen,
    )

    np.testing.assert_allclose(
        reconstructed,
        background,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        correction,
        np.zeros(3),
        atol=1e-12,
    )


def test_reconstruct_satisfies_measurement_constraints(pbdw):

    chosen, Q, _, _ = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    y = np.array([2., -1.])

    background, correction = pbdw.reconstruct(
        y=y,
        Q=Q,
        chosen=chosen,
    )

    reconstructed = background + correction

    measured = pbdw.sensors[chosen] @ reconstructed

    np.testing.assert_allclose(
        measured,
        y,
        atol=1e-12,
    )


def test_reconstruct_background_belongs_to_reduced_space(pbdw):

    chosen, Q, _, _ = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    y = np.array([1., 2.])

    background, correction = pbdw.reconstruct(
        y=y,
        Q=Q,
        chosen=chosen,
    )

    # The background belongs to span(Z).
    coefficients = np.linalg.lstsq(
        pbdw.Z.T,
        background,
        rcond=None,
    )[0]

    reconstructed_background = pbdw.Z.T @ coefficients

    np.testing.assert_allclose(
        background,
        reconstructed_background,
        atol=1e-12,
    )


def test_reconstruct_correction_belongs_to_measurement_space(pbdw):

    chosen, Q, _, _ = pbdw.build(
        M_max=2,
        tol_stab=0.9,
    )

    y = np.array([2., 1.])

    _, correction = pbdw.reconstruct(
        y=y,
        Q=Q,
        chosen=chosen,
    )

    # The correction belongs to span(Q).
    coefficients = np.linalg.lstsq(
        Q,
        correction,
        rcond=None,
    )[0]

    reconstructed_correction = Q @ coefficients

    np.testing.assert_allclose(
        correction,
        reconstructed_correction,
        atol=1e-12,
    )
