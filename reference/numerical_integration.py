import numpy as np

def build_trapezoidal_matrix(omega):
    """ Build the lumped mass matrix which applies the trapezoidal rule for integration.

    Args:
        I (np.ndarray( N ), float) : Grid array

    Returns:
        Mass (np.ndarray( N, N), float): Matrix such that F.T @ Mass @ F = sum_k (f(x_{k-1}) + f(x_k))/2 simeq int_omega f(w)dw
    """
    dw = np.diff(omega)
    w = np.zeros(len(omega))
    w[:-1] += dw / 2
    w[1:] += dw / 2

    return np.diag(w)

def compute_integral(f, massMatrix):
    """ Returns the integral of f with respect to the given massMatrix

    Args:
        f (np.ndarray(N, float): Vector of the function values at the nodes 
        massMatrix ((N,N), float): Matrix such that F.T @ Mast @ F = sum_k (f(x_{k-1}) + f(x_k))/2 simeq int_omega f(w)dw
        massMatrix must be the massMatrix associated to the nodes on which f is discretized.

    Returns:
        int_F : sum_k (f(x_{k-1}) + f(x_k))/2 simeq int_omega f(w)dw
    """
    return f.T @ massMatrix & f
