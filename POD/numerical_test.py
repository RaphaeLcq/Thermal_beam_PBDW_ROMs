import sys 
import os 

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
from POD import build_snapshots


from config import  c, q, L, N, T, n_steps, dt, t
from reference import mesh 
from utils import *

x, h, elements = mesh.build_mesh(L, N)
parameter_grid = build_snapshots.generate_paramer_grid(8e-2,1.2e-1,2)
snapshots = build_snapshots.generate_snapshots(parameter_grid, x, t, q, c) # Shape (N+1, (n_steps + 1)*N_parameters)

from POD import POD 

test_POD = POD.POD()
test_POD.build_POD(snapshots, tol = 0) # Keep as much modes as max(N+1, n_steps * N_parameters) to showcase all the POD vectors.
test_POD.plot_energy_histogram(relative = True)

total_energy = np.cumsum(test_POD.singular_values**2)[-1]


# test_POD.truncate_basis(5)

relative_norm_tol = 1e-5 # Ratio tolerance between first singular value and last kept one.

N_truncated = np.where(test_POD.singular_values/test_POD.singular_values[0] < relative_norm_tol)[0][0]

test_POD.truncate_basis(N_truncated)
truncated_energy = np.cumsum(test_POD.singular_values**2)[-1]
print( f"Retained energy after truncating to {N_truncated} modes : ", truncated_energy / total_energy )

from reference import *
from utils import *

M,K = assembly.assemble_matrices(elements, h)
F = assembly.assemble_load(N, q, c)
test_POD.set_reduced_matrices(M, K, F)

alpha_test = 1.1e-1
k = alpha_test * c
uPOD_t = test_POD.approximate_timespace(parameter=alpha_test, n_steps = n_steps, dt = dt)

plot_module.heat_map(x = x,t = t, u = uPOD_t, title = "Space-time heatmap of the POD")

u_ref = reference_sol.ref_sol(x, t, q, k, alpha_test, L, 50)

plot_module.heat_map(x = x,t = t, u = u_ref)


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