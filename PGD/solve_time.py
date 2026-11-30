import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
from scipy.linalg import solve_triangular
from reference.numerical_integration import compute_integral


def build_D(n_steps, dt):
    """ Implcit Euler matrix acting on T[1:] (T_0 = 0). """
    return (np.eye(n_steps) - np.eye(n_steps, k=-1)) / dt


def compute_left_coefficients(X, M, K, Lbda, mu, w_mu):
    a = (X @ M @ X) * compute_integral(Lbda**2, w_mu)
    b = (X @ K @ X) * compute_integral(Lbda**2 * mu, w_mu)
    return a, b


def compute_RHS(X, Lbda, X_list, T_list, Lbda_list, M, K, D, mu, w_mu, Q, g_t):
    """ Q: spatial source vector, g_t: time profile at t_1..t_n (length n_steps). """
    RHS = (X @ Q) * compute_integral(Lbda, w_mu) * g_t

    for Xk, Tk, Lk in zip(X_list, T_list, Lbda_list):
        Tk_r = Tk[1:]
        RHS -= (X @ M @ Xk) * compute_integral(Lbda * Lk, w_mu) * (D @ Tk_r)
        RHS -= (X @ K @ Xk) * compute_integral(Lbda * Lk * mu, w_mu) * Tk_r

    return RHS


def implicit_euler(X, Lbda, X_list, T_list, Lbda_list, M, K, D, mu, w_mu, Q, g_t):
    n_steps = D.shape[0]
    a, b = compute_left_coefficients(X, M, K, Lbda, mu, w_mu)
    RHS = compute_RHS(X, Lbda, X_list, T_list, Lbda_list, M, K, D, mu, w_mu, Q, g_t)

    A = a * D + b * np.eye(n_steps)
    T_r = solve_triangular(A, RHS, lower=True)
    return np.concatenate(([0.0], T_r))