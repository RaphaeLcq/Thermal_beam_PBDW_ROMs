import numpy as np
import utils.reference_sol
from config import alpha, c, k, q, L, N, T, n_steps, dt, t

def parameter_test(parameter_grid, spatial_grid, temporal_grid, q, k):

    N_parameters = parameter_grid.shape[0]
    X = np.zeros((N_parameters, n_steps + 1, N + 1))
    for parameter, n_param in enumerate(parameter_grid):
        X[n_param, : , :] = utils.reference_sol.ref_sol(spatial_grid, temporal_grid, q, k, parameter, L)
    return X





def generate_paramer_grid(a, b, N_parameters):
    """
    Generate a parameter grid between a and b.

    Args:
        a (float): Starting value
        b (float): End value
        N (int): Number of steps
    
    Returns:
        parameter_grid(np.ndarray(N, float)): Grid of N parameters with values between a and b.        
    """

    return np.linspace(a,b,N)