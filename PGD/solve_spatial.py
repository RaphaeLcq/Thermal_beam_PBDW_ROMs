# AI Generated

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
from utils.numerical_integration import compute_integral


def compute_left_matrix(M, K, T, D, w_t, Lbda, mu, w_mu):
    """ Left operator A M + B K. This works only because T(0) = 0. 


    Args:
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        D (np.ndarray(N, N)): Derivation matrix
        w_t (np.ndarray(n_steps + 1,)): Time integration weights
        Lbda (np.ndarray(N_parameters + 1, )) : Parameter mode
        mu (np.ndarray(N_parameters + 1, )): Parameter discretization
        w_mu (np.ndarray(N_parameters + 1, )): Parameter integration weights

    Returns:
       LHS (np.ndarray(N+1, N+1)) : Left hand side of the spatial problem.
    """
    A = compute_integral(T[1:] * (D @ T[1:]), w_t[1:]) * compute_integral(Lbda**2, w_mu)
    B = compute_integral(T * T, w_t) * compute_integral(mu * Lbda**2, w_mu)
    return A * M + B * K


def compute_RHS(T, Lbda, X_list, T_list, Lbda_list, M, K, D, w_t, mu, w_mu, F, g_t):
    """   

    Args:
        T (np.ndarray(n_steps + 1,)): Time mode
        Lbda (np.ndarray(N_parameters + 1, )) : Parameter mode
        X_list (list(np.ndarray(N+1,), n)): List of spatial modes
        T_list (list(np.ndarray(n_steps+1,), n)): List of time modes
        Lbda_list (list(np.ndarray(N_parameters+1,), n)): List of parameter modes
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        D (np.ndarray(N, N)): Derivation matrix
        w_t (np.ndarray(n_steps + 1,)): Time integration weights
        mu (np.ndarray(N_parameters + 1, )): Parameter discretization
        w_mu (np.ndarray(N_parameters + 1, )): Parameter integration weights
        F (np.ndarray(N+1, )): Source vector (spatial component)
        g_t (np.ndarray(n_steps+1, )): Source vector (time component)

    Returns:
        RHS (np.ndarray(N+1, N+1)) : Left hand side of the spatial problem.
    """
    RHS = F * compute_integral(T[1:] * g_t, w_t[1:]) * compute_integral(Lbda, w_mu)

    for X_k, T_k, Lbda_k in zip(X_list, T_list, Lbda_list):
        cM = compute_integral(T[1:] * (D @ T_k[1:]), w_t[1:]) * compute_integral(Lbda * Lbda_k, w_mu)
        cK = compute_integral(T * T_k, w_t) * compute_integral(mu * Lbda * Lbda_k, w_mu)
        RHS = RHS - cM * (M @ X_k) - cK * (K @ X_k)

    return RHS


def solve_spatial(T, Lbda, X_list, T_list, Lbda_list, M, K, D, w_t, mu, w_mu, Q, g_t,
                  dirichlet_dofs=None):
    """  Solves (A M + B K) X = RHS. If dirichlet_dofs is given, X is set to 0 there
        (homogeneous Dirichlet) and the system is solved on the free dofs only. 


    Args:
        T (np.ndarray(n_steps + 1,)): Time mode
        Lbda (np.ndarray(N_parameters + 1, )) : Parameter mode
        X_list (list(np.ndarray(N+1,), n)): List of spatial modes
        T_list (list(np.ndarray(n_steps+1,), n)): List of time modes
        Lbda_list (list(np.ndarray(N_parameters+1,), n)): List of parameter modes
        M (np.ndarray(N+1, N+1)): Mass matrix
        K (np.ndarray(N+1, N+1)): Stiffness matrix
        D (np.ndarray(N, N)): Derivation matrix
        w_t (np.ndarray(n_steps + 1,)): Time integration weights
        mu (np.ndarray(N_parameters + 1, )): Parameter discretization
        w_mu (np.ndarray(N_parameters + 1, )): Parameter integration weights
        F (np.ndarray(N+1, )): Source vector (spatial component)
        g_t (np.ndarray(n_steps+1, )): Source vector (time component)
        dirichlet_dofs (List, optional): Index of the homogeneous Dirichlet. 
                                        Defaults to None.

    Returns:
        X (np.ndarray(N+1, )): New spatial mdoe
    """
    A = compute_left_matrix(M, K, T, D, w_t, Lbda, mu, w_mu)
    RHS = compute_RHS(T, Lbda, X_list, T_list, Lbda_list, M, K, D, w_t, mu, w_mu, Q, g_t)

    if dirichlet_dofs is None:
        return np.linalg.solve(A, RHS)

    free = np.setdiff1d(np.arange(M.shape[0]), dirichlet_dofs)
    X = np.zeros(M.shape[0], dtype=float)
    X[free] = np.linalg.solve(A[np.ix_(free, free)], RHS[free])
    return X