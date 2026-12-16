
import numpy as np
import pytest

from PGD.PGD import PGD


@pytest.fixture
def pgd():
    """Small PGD instance with two spatial, temporal and parameter modes."""
    model = PGD.__new__(PGD)

    model.built = True
    model.orthonormalized = False
    model.R = None

    model.M = np.array([
        [2.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    model.N_PGD = 2

    model.X_list = [
        np.array([1.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 1.0]),
    ]

    model.T_list = [
        np.array([1.0, 2.0]),
        np.array([2.0, 1.0]),
    ]

    model.Lbda_list = [
        np.array([1.0, 0.5]),
        np.array([0.5, 1.0]),
    ]

    model.timeWeights = np.array([0.5, 0.5])
    model.criteron_history = []

    return model


# ------------------------------------------------------------------
# Convergence
# ------------------------------------------------------------------

def test_check_convergence(pgd):
    T_new = np.array([2.0, 2.0])
    T_old = np.array([1.0, 1.0])

    result = pgd._PGD__check_convergence(T_new, T_old)

    assert result == pytest.approx(2.0)


def test_check_convergence_rejects_zero_reference(pgd):
    T_new = np.array([1.0, 1.0])
    T_old = np.zeros(2)

    with pytest.raises(ValueError, match="zero reference norm"):
        pgd._PGD__check_convergence(T_new, T_old)


# ------------------------------------------------------------------
# Reconstruction without orthonormalization
# ------------------------------------------------------------------

def test_reconstruct_one_value(pgd):
    result = pgd.reconstruct_one_value(
        space_index=0,
        time_index=1,
        parameter_index=0,
    )

    expected = (
        pgd.X_list[0][0] * pgd.T_list[0][1] * pgd.Lbda_list[0][0]
        + pgd.X_list[1][0] * pgd.T_list[1][1] * pgd.Lbda_list[1][0]
    )

    assert result == pytest.approx(expected)


def test_reconstruct_spacetime_trajectory(pgd):
    result = pgd.reconstruct_spacetime_trajectory(parameter_index=0)

    assert result.shape == (2, 3)

    expected = sum(
        np.outer(T, X) * L[0]
        for X, T, L in zip(
            pgd.X_list,
            pgd.T_list,
            pgd.Lbda_list,
        )
    )

    np.testing.assert_allclose(result, expected)


def test_reconstruct_full_solution(pgd):
    result = pgd.reconstruct_full_solution()

    assert result.shape == (2, 2, 3)

    expected = np.einsum(
        "kl,kj,ki->lji",
        np.stack(pgd.Lbda_list),
        np.stack(pgd.T_list),
        np.stack(pgd.X_list),
    )

    np.testing.assert_allclose(result, expected)


# ------------------------------------------------------------------
# Orthonormalization
# ------------------------------------------------------------------

def test_orthonormalize_requires_built_pgd(pgd):
    pgd.built = False

    with pytest.raises(Exception, match="after spatial mode reconstructions"):
        pgd.orthonormalize()


def test_orthonormalize_preserves_reconstruction(pgd):
    reference = pgd.reconstruct_full_solution()

    pgd.orthonormalize()

    reconstructed = pgd.reconstruct_full_solution()

    np.testing.assert_allclose(
        reconstructed,
        reference,
        atol=1e-12,
    )

    X = np.stack(pgd.X_list)

    np.testing.assert_allclose(
        X @ pgd.M @ X.T,
        np.eye(pgd.N_PGD),
        atol=1e-12,
    )

    assert pgd.orthonormalized
    assert pgd.R.shape == (pgd.N_PGD, pgd.N_PGD)


def test_orthonormalized_reconstruct_one_value(pgd):
    reference = pgd.reconstruct_one_value(0, 1, 0)

    pgd.orthonormalize()

    result = pgd.reconstruct_one_value(0, 1, 0)

    assert result == pytest.approx(reference)


def test_orthonormalized_reconstruct_spacetime_trajectory(pgd):
    reference = pgd.reconstruct_spacetime_trajectory(0)

    pgd.orthonormalize()

    result = pgd.reconstruct_spacetime_trajectory(0)

    np.testing.assert_allclose(result, reference, atol=1e-12)


def test_orthonormalized_reconstruct_full_solution(pgd):
    reference = pgd.reconstruct_full_solution()

    pgd.orthonormalize()

    result = pgd.reconstruct_full_solution()

    np.testing.assert_allclose(result, reference, atol=1e-12)
