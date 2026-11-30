# AI Generated
import numpy as np
from reference.mesh import build_mesh


def test_mesh_number_of_nodes():
    L, N = 1.0, 50

    x, h, elements = build_mesh(L, N)

    assert len(x) == N + 1


def test_mesh_boundaries():
    L, N = 2.0, 20

    x, h, elements = build_mesh(L, N)

    assert np.isclose(x[0], 0.0)
    assert np.isclose(x[-1], L)


def test_mesh_uniformity():
    L, N = 1.0, 50

    x, h, elements = build_mesh(L, N)

    assert np.allclose(np.diff(x), h)


def test_mesh_connectivity():
    L, N = 1.0, 10

    x, h, elements = build_mesh(L, N)

    expected_elements = np.column_stack((
        np.arange(N),
        np.arange(1, N + 1)
    ))

    assert np.array_equal(elements, expected_elements)