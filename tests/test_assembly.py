# AI Generated

import numpy as np
from reference.assembly import loc_stiff, loc_mass


def test_loc_stiff():
    h = 0.2

    expected = 1/h * np.array([
        [1, -1],
        [-1, 1]
    ])

    assert np.allclose(loc_stiff(h), expected)


def test_loc_mass():
    h = 0.2

    expected = h/6 * np.array([
        [2, 1],
        [1, 2]
    ])

    assert np.allclose(loc_mass(h), expected)

from reference.assembly import assemble_matrices


def test_assemble_matrices():
    h = 0.5

    elements = np.array([
        [0, 1],
        [1, 2]
    ])

    M, K = assemble_matrices(elements, h)

    expected_M = h/6 * np.array([
        [2, 1, 0],
        [1, 4, 1],
        [0, 1, 2]
    ])

    expected_K = 1/h * np.array([
        [1, -1, 0],
        [-1, 2, -1],
        [0, -1, 1]
    ])

    assert np.allclose(M, expected_M)
    assert np.allclose(K, expected_K)

def test_assembled_matrices_symmetry():
    elements = np.array([
        [0, 1],
        [1, 2],
        [2, 3]
    ])

    M, K = assemble_matrices(elements, h=1/3)

    assert np.allclose(M, M.T)
    assert np.allclose(K, K.T)


def test_assembled_matrices_shape():
    N = 10
    elements = np.column_stack((
        np.arange(N),
        np.arange(1, N+1)
    ))

    M, K = assemble_matrices(elements, h=1/N)

    assert M.shape == (N+1, N+1)
    assert K.shape == (N+1, N+1)


from reference.assembly import assemble_load


def test_assemble_load():
    N = 10
    q = 2.0
    c = 4.0

    f = assemble_load(N, q, c)

    expected = np.zeros(N+1)
    expected[0] = q/c

    assert np.allclose(f, expected)


def test_assemble_load_shape():
    N = 10

    f = assemble_load(N, q=1.0, c=1.0)

    assert f.shape == (N+1,)


def test_assemble_load_zero_flux():
    N = 10

    f = assemble_load(N, q=0.0, c=1.0)

    assert np.allclose(f, 0.0)

def test_positive_eigenvalues():
    
    elements = np.array([
        [0, 1],
        [1, 2],
        [2, 3]
    ])

    M, K = assemble_matrices(elements, h=1/3)

    assert np.all(np.linalg.eigvalsh(M) > 0)

def test_Stiffness_kernel():
    
    elements = np.array([
        [0, 1],
        [1, 2],
        [2, 3]
    ])

    M, K = assemble_matrices(elements, h=1/3)

    assert np.allclose( K @ np.ones(4), 0)

