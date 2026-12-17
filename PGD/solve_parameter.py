import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
from utils.numerical_integration import compute_integral

def compute_left_coefficients(X, M, K, T, D, w_t, alpha):
    """
    Compute the left integral coefficients of the parameter problem.
    This works only because T(0) = 0. alpha can be a float or an array. 


    Args:
        X (np.ndarray(N+1,)): Spatial mode
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        T (np.ndarray(n_steps + 1,)): Time mode
        D (np.ndarray(N, N)): Derivation matrix
        w_t (np.ndarray(n_steps + 1,)): Time integration weights
        alpha (float) or (np.ndarray(N_parameters, )): Parameter value

    Returns:
        a + alpha*b : left integral coefficient of the parameter problem
    """
    a = compute_integral(T[1:] * (D @ T[1:]), w_t[1:]) * (X @ M @ X)
    b = (X @ K @ X) * compute_integral(T * T, w_t)
    return a + alpha * b


def compute_RHS(X, T, X_list, T_list, Lbda_list, M, K, D, w_t, F, g_t, alpha):
    """Returns the RHS at every alpha of the grid (array of size N_parameters).

    Args:
        X (np.ndarray(N+1,)): Spatial mode
        D (np.ndarray(N, N)): Derivation matrix
        X_list (list(np.ndarray(N+1,), n)): List of spatial modes
        T_list (list(np.ndarray(n_steps+1,), n)): List of time modes
        Lbda_list (list(np.ndarray(N_parameters+1,), n)): List of parameter modes
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        D (np.ndarray(N, N)): Derivation matrix
        w_t (np.ndarray(n_steps + 1,)): Time integration weights
        F (np.ndarray(N+1, )): Source vector (spatial component)
        g_t (np.ndarray(n_steps+1, )): Source vector (time component)
        alpha (float) or (np.ndarray(N_parameters + 1, )): Parameter value

    Returns:
        RHS (float) or (np.ndarray(N_parameters + 1, )) : RHS of the parameter problem
    """

    RHS = (X @ F) * compute_integral(T[1:] * g_t, w_t[1:]) * np.ones_like(alpha)

    for X_k, T_k, Lbda_k in zip(X_list, T_list, Lbda_list):
        I_M = compute_integral(T[1:] * (D @ T_k[1:]), w_t[1:])
        I_K = compute_integral(T * T_k, w_t)
        RHS -= Lbda_k * ((X @ M @ X_k) * I_M + alpha * (X @ K @ X_k) * I_K)

    return RHS


def build_Lbda(X, T, X_list, T_list, Lbda_list, M, K, D, w_t, F, g_t, parameter_grid):
    """ Compute the algebraic solution to the parameter problem of the alternate direction problem from the PGD.

    Args:
        X (np.ndarray(N+1,)): Spatial mode
        T (np.ndarray(n_steps + 1,)): Time mode
        X_list (list(np.ndarray(N+1,), n)): List of spatial modes
        T_list (list(np.ndarray(n_steps+1,), n)): List of time modes
        Lbda_list (list(np.ndarray(N_parameters+1,), n)): List of parameter modes
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        D (np.ndarray(N, N)): Derivation matrix
        w_t (np.ndarray(n_steps + 1,)): Time integration weights
        F (np.ndarray(N+1, )): Source vector (spatial component)
        g_t (np.ndarray(n_steps+1, )): Source vector (time component)
        parameter_grid (np.ndarray(N_parameters + 1, )): Parameter discretization

    Returns:
        Lbda (np.ndarray(N_parameters + 1, )) : New parameter mode
    """

    RHS = compute_RHS(X, T, X_list, T_list, Lbda_list, M, K, D, w_t, F, g_t, parameter_grid)
    left = compute_left_coefficients(X, M, K, T, D, w_t, parameter_grid)
    return RHS / left