import numpy as np

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import utils.reference_sol

def parameter_test(parameter_grid, spatial_grid, temporal_grid, q, k):

    L = parameter_grid[-1]
    N = spatial_grid.shape[0] - 1
    n_steps = temporal_grid.shape[0] - 1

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

    return np.linspace(a,b,N_parameters)