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