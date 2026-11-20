import numpy as np

def ref_sol(x, t, q, k, alpha, L, N_max):
    """ Reference solution to the 1D thermal problem in a beam

    u_ref =  q/ (c alpha) * (x -L ) + sum_0^infty 1/(2n + 1)^2 * cos( (2n + 1) pi x / 2L ) * exp( -alpha [(2n + 1) pi / 2L] * t )

    Args:
        x (np.ndarray(N+1, float)): Mesh
        t (np.ndarray(n_steps +1), float ): Time discretization
        q (float): Heat flux
        k (float): Thermal conductivity
        alpha (float): Thermal resistance
        L (float): Length of the beam
        N_max (int): Maximum number of modes in u_ref

    Returns:
        _type_: _description_
    """

    u_ref = q/k * (L - x)   
    C = 8*q*L/(k * np.power(np.pi,2))

    for n in range(N_max):

        u_ref_norm = np.linalg.norm(u_ref, 'fro')
        relative_diff = np.linalg.norm( (u_ref - C * 1/np.power(2*n + 1, 2) * np.cos( (2*n + 1)*np.pi * x/(2*L))*np.exp( -alpha * np.power( (2*n  + 1)*np.pi/(2*L, 2) * t)))/u_ref_norm, 'fro')
        if relative_diff < 1e-8:
            return u_ref
        u_ref += C * 1/np.power(2*n + 1, 2) * np.cos( (2*n + 1)*np.pi * x/(2*L))*np.exp( -alpha * np.power( (2*n  + 1)*np.pi/(2*L, 2) * t))

    return u_ref