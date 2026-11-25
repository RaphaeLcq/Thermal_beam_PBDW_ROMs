import build_snapshots
import os
import sys 
import numpy as np

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from config import alpha, c, k, q, L, N, T, n_steps, dt, t
from reference import mesh 

x, h, elements = mesh.build_mesh(L, N)
parameter_grid = build_snapshots.generate_paramer_grid(8e-2,1.2e-1,2)
snapshots = build_snapshots.generate_snapshots(parameter_grid, x, t, q, k)

print("Snapshots shape : ", snapshots.shape)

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
