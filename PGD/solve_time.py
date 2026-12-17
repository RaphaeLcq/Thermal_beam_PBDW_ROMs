import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
from scipy.linalg import solve_triangular
from utils.numerical_integration import compute_integral


def build_D(n_steps, dt):
    """ Implcit Euler matrix acting on T[1:] (T_0 = 0).


    Args:
        n_steps (int): Number of time steps from 0 to T.
        dt (float): Time step

    Returns:
        D: Derivation matrix
    """
    return (np.eye(n_steps) - np.eye(n_steps, k=-1)) / dt


def compute_left_coefficients(X, M, K, Lbda, mu, w_mu):
    """ Compute the left coefficient of the ODE

    Args:
        X (np.ndarray(N+1,)): Spatial mode
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        Lbda (np.ndarray(N_parameters + 1, )) : Parameter mode
        mu (np.ndarray(N_parameters + 1, )): Parameter discretization
        w_mu (np.ndarray(N_parameters + 1, )): Parameter integration weights

    Returns:
        a (float): First coefficient of the ODE problem
        b (float): Second coefficient of the ODE problem
    """
    a = (X @ M @ X) * compute_integral(Lbda**2, w_mu)
    b = (X @ K @ X) * compute_integral(Lbda**2 * mu, w_mu)
    return a, b


def compute_RHS(X, Lbda, X_list, T_list, Lbda_list, M, K, D, mu, w_mu, F, g_t):
    """ 

    Args:
        X (np.ndarray(N+1,)): Spatial mode
        Lbda (np.ndarray(N_parameters + 1, )) : Parameter mode
        X_list (list(np.ndarray(N+1,), n)): List of spatial modes
        T_list (list(np.ndarray(n_steps+1,), n)): List of time modes
        Lbda_list (list(np.ndarray(N_parameters+1,), n)): List of parameter modes
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        D (np.ndarray(N, N)): Derivation matrix
        mu (np.ndarray(N_parameters + 1, )): Parameter discretization
        w_mu (np.ndarray(N_parameters + 1, )): Parameter integration weights
        F (np.ndarray(N+1, )): Source vector (spatial component)
        g_t (np.ndarray(n_steps+1, )): Source vector (time component)

    Returns:
        RHS (np.ndarray(n_steps + 1, )) : RHS of the ODE problem
    """

    RHS = (X @ F) * compute_integral(Lbda, w_mu) * g_t

    for Xk, Tk, Lk in zip(X_list, T_list, Lbda_list):
        Tk_r = Tk[1:]
        RHS -= (X @ M @ Xk) * compute_integral(Lbda * Lk, w_mu) * (D @ Tk_r)
        RHS -= (X @ K @ Xk) * compute_integral(Lbda * Lk * mu, w_mu) * Tk_r

    return RHS


def implicit_euler(X, Lbda, X_list, T_list, Lbda_list, M, K, D, mu, w_mu, F, g_t):
    """ Solve the ODE problem with an implicit Euler scheme

    Args:
        X (np.ndarray(N+1,)): Spatial mode
        Lbda (np.ndarray(N_parameters + 1, )) : Parameter mode
        X_list (list(np.ndarray(N+1,), n)): List of spatial modes
        T_list (list(np.ndarray(n_steps+1,), n)): List of time modes
        Lbda_list (list(np.ndarray(N_parameters+1,), n)): List of parameter modes
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        D (np.ndarray(N, N)): Derivation matrix
        mu (np.ndarray(N_parameters + 1, )): Parameter discretization
        w_mu (np.ndarray(N_parameters + 1, )): Parameter integration weights
        F (np.ndarray(N+1, )): Source vector (spatial component)
        g_t (np.ndarray(n_steps+1, )): Source vector (time component)

    Returns:
        T (np.ndarray(n_steps + 1, )): New time mode
    """
    n_steps = D.shape[0]
    a, b = compute_left_coefficients(X, M, K, Lbda, mu, w_mu)
    RHS = compute_RHS(X, Lbda, X_list, T_list, Lbda_list, M, K, D, mu, w_mu, F, g_t)

    A = a * D + b * np.eye(n_steps)
    T_r = solve_triangular(A, RHS, lower=True)
    return np.concatenate(([0.0], T_r))