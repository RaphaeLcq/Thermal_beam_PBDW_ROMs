import numpy as np


def implicit_euler(M, K, N, f, dt, n_steps, alpha):
    """ Solve the time-dependent FEM with an implicit Euler scheme

    Args:
        M (np.ndarray((N,N), float) : Mass matrix
        K (np.ndarray((N,N), float) : Stiffness matrix
        N (int): Number of elements
        f (np.ndarray(N+1, float)): Thermal load in the RHS of the weak PDE
        dt (float): Uniform time step
        n_steps (int): Number of time step from 0 to the final time
        alpha (float): alpha = q/c is the thermal diffusion 

    Returns:
        u_t (np.ndarray((n_steps, N+1), float) ): u_t[i] is the spatial coefficients of the solution $u$ at t = i * dt
    """
    u = np.zeros(N+1)
    u_t = [u.copy()] ## empty list to store the values of u over time

    ## We consider a reduced system to N dofs
    M_r = M[:N, :N]
    K_r = K[:N, :N]
    f_r = f[:N]
    u_r = u[:N]

    A_r = dt * alpha * K_r + M_r

    for step in range(1, n_steps+1):

        RHS = dt * f_r + np.dot(M_r, u_r)
        u_r = np.linalg.solve(A_r, RHS)
        u = np.zeros(N+1)
        u[:N] = u_r
        u_t.append(u.copy())

    return np.array(u_t)