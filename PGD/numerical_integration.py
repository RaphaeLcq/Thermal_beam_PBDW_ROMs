import numpy as np

def build_trapezoidal_matrix(I):
    """ Build the lumped mass matrix which applies the trapezoidal rule for integration.

    Args:
        I (np.ndarray( N ), float) : Grid array

    Returns:
        Mass (np.ndarray( N, n_steps + 1), float): Matrix such that F.T @ Mast @ F = sum_k (f(x_{k-1}) + f(x_k))/2
    """
    dI = np.diff(I)
    w = np.zeros(len(I))
    w[:-1] += dI / 2
    w[1:] += dI / 2

    return np.diag(w)

    