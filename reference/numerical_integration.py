import numpy as np

def build_integration_weights(t):
    """ Quadrature weights such that int_0^T f(t) dt ≈ w @ F, with F_i = f(t_i).

    Args:
        t (np.ndarray(n_steps + 1,)): Grid.
    Returns:
        w (np.ndarray(n_steps + 1,)): Trapezoidal weights.
    """
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    w = np.zeros(len(t))
    w[:-1] += dt / 2
    w[1:] += dt / 2

    return w


def compute_integral(f, weights):
    """ Quadrature: int f ≈ sum_i w_i f_i = int_Omg f(w)dw.

    Args:
        f (np.ndarray(n,)): Values of f at the nodes.
        weights (np.ndarray(n,)): Quadrature weights (e.g. trapezoidal).

    Returns:
        float: weights @ f
    """
    return  weights.T @ f

def normalize_weights(f, weights):

    if np.all(f == 0):
        raise ValueError("A null function was given to normalize")

    normalized_f = f.copy()

    norm = np.sqrt(compute_integral(f**2, weights))

    normalized_f = f / norm 

    return normalized_f, norm

def normalize_mass(f, M):
    if np.all(f == 0):
        raise ValueError("A null function was given to normalize")

    normalized_f = f.copy()

    norm = np.sqrt( f.T @ M @ f )
    normalized_f = f / norm

    return normalized_f, norm