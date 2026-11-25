import numpy as np

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import utils.reference_sol

def generate_snapshots(parameter_grid, spatial_grid, temporal_grid, q, c):
    """ Generate a set of snapshots for a given parameter grid.

    Args:
        parameter_grid(np.ndarray(N_parameters, float)): Grid of N parameters with values between a and b.        
        spatial_grid (np.ndarray(N, float)): Spatial mesh of N elements
        temporal_grid (np.ndarray(n_steps, float)): Temporal discretization with n_steps timesteps
        q (float): Heat flux source
        c (float) : _description
    Returns:
        S (np.ndarray( (N + 1, N_parameters * (n_steps + 1)) )): Snapshot matrix of the spatial PDE solution for each parameters and time
    """

    L = spatial_grid[-1]
    N = spatial_grid.shape[0] - 1
    n_steps = temporal_grid.shape[0] - 1

    N_parameters = parameter_grid.shape[0]

    S = np.zeros((N_parameters, n_steps + 1, N + 1))
    for n_param, parameter  in enumerate(parameter_grid):
        k = c * parameter
        S[n_param, :, :] = utils.reference_sol.ref_sol(spatial_grid, temporal_grid, q, k, parameter, L)

    S = S.reshape((-1, N + 1)).T

    return S


def generate_paramer_grid(a, b, N_parameters):
    """
    Generate a parameter grid between a and b.

    Args:
        a (float): Starting value
        b (float): End value
        N (int): Number of steps
    
    Returns:
        parameter_grid(np.ndarray(N_parameters, float)): Grid of N parameters with values between a and b.        
    """

    return np.linspace(a,b,N_parameters)