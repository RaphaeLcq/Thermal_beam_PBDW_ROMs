import numpy as np

def ref_sol(x, t, q, c, alpha, L, N_max = 50, tol=1e-6):
    """ Reference solution to the 1D thermal problem in a beam

    u_ref(x,t) = q/(c * alpha) * (L-x)
                 - sum_{n>=0} C/(2n+1)^2 * cos((2n+1) pi x / (2L))
                              * exp(-alpha * ((2n+1) pi / (2L))^2 * t),
    with C = 8 q L / (k pi^2)   (zero initial condition, u(L,t)=0).

    Args:
        x (np.ndarray(N+1, float)): Mesh
        t (np.ndarray(n_steps+1, float)): Time discretization
        q (float): Heat flux
        k (float): Thermal conductivity
        alpha (float): Thermal diffusivity
        L (float): Length of the beam
        N_max (int): Maximum number of modes in u_ref
        tol (float): Relative tolerance on the last added mode

    Returns:
        u_ref (np.ndarray((n_steps+1, N+1), float)): u_ref[i] is the full
        space function at time t[i]
    """
    x = np.asarray(x, dtype=float)[None, :]   # (1, N+1)
    t = np.asarray(t, dtype=float)[:, None]   # (n_steps+1, 1)

    C = 8 * q * L / (c * alpha * np.pi**2)  
    u_ref = np.broadcast_to(q / (c * alpha) * (L - x), (t.shape[0], x.shape[1])).copy()

    for n in range(N_max):
        lam = (2 * n + 1) * np.pi / (2 * L)
        term = C / (2 * n + 1)**2 * np.cos(lam * x) * np.exp(-alpha * lam**2 * t)
        u_ref -= term
        if np.linalg.norm(term, 'fro') < tol * np.linalg.norm(u_ref, 'fro'):
            break
    u_ref[t[:, 0] == 0.0, :] = 0.0
    return u_ref