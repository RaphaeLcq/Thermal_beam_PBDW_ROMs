import numpy as np


def build_mesh(L, N):
    """ Build the mesh with respect to the length of the beam and the number of spatial elements.

    Args:
        L (float): Length of the beam
        N (int): Number of elements

    Returns:
        x (np.ndarray(N+1, float)): Mesh
        h (float): Uniform spatial step
        elements (np.ndarray((N,2), int)): element[i] returns the elements seen by the i-th basis function
    """
    x = np.linspace(0.0, L, N + 1)
    h = L / N

    elements = np.column_stack((
        np.arange(N),
        np.arange(1, N + 1)
    ))

    return x, h, elements