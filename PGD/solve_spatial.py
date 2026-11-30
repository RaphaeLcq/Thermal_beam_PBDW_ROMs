# AI Generated

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
from reference.numerical_integration import compute_integral


def compute_left_matrix(M, K, T, D, w_t, Lbda, mu, w_mu):
    """ Left operator A M + B K. This works only because T(0) = 0. """
    A = compute_integral(T[1:] * (D @ T[1:]), w_t[1:]) * compute_integral(Lbda**2, w_mu)
    B = compute_integral(T * T, w_t) * compute_integral(mu * Lbda**2, w_mu)
    return A * M + B * K


def compute_RHS(T, Lbda, X_list, T_list, Lbda_list, M, K, D, w_t, mu, w_mu, Q, g_t):
    """ Q: spatial source vector, g_t: time profile at t_1..t_n (length n_steps). """
    RHS = Q * compute_integral(T[1:] * g_t, w_t[1:]) * compute_integral(Lbda, w_mu)

    for X_k, T_k, Lbda_k in zip(X_list, T_list, Lbda_list):
        cM = compute_integral(T[1:] * (D @ T_k[1:]), w_t[1:]) * compute_integral(Lbda * Lbda_k, w_mu)
        cK = compute_integral(T * T_k, w_t) * compute_integral(mu * Lbda * Lbda_k, w_mu)
        RHS = RHS - cM * (M @ X_k) - cK * (K @ X_k)

    return RHS


def solve_spatial(T, Lbda, X_list, T_list, Lbda_list, M, K, D, w_t, mu, w_mu, Q, g_t,
                  dirichlet_dofs=None):
    """ Solves (A M + B K) X = RHS. If dirichlet_dofs is given, X is set to 0 there
        (homogeneous Dirichlet) and the system is solved on the free dofs only. """
    A = compute_left_matrix(M, K, T, D, w_t, Lbda, mu, w_mu)
    RHS = compute_RHS(T, Lbda, X_list, T_list, Lbda_list, M, K, D, w_t, mu, w_mu, Q, g_t)

    if dirichlet_dofs is None:
        return np.linalg.solve(A, RHS)

    free = np.setdiff1d(np.arange(M.shape[0]), dirichlet_dofs)
    X = np.zeros(M.shape[0], dtype=float)
    X[free] = np.linalg.solve(A[np.ix_(free, free)], RHS[free])
    return X