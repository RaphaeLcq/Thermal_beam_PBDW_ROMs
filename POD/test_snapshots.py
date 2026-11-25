import build_snapshots
import os
import sys 
import numpy as np

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from config import alpha, c, k, q, L, N, T, n_steps, dt, t
from reference import mesh 

x, h, elements = mesh.build_mesh(L, N)
parameter_grid = build_snapshots.generate_paramer_grid(8e-2,1.2e-1,100)
snapshots = build_snapshots.generate_snapshots(parameter_grid, x, t, q, k)

print("Snapshots shape : ", snapshots.shape)

from POD import POD 

test_POD = POD.POD()
test_POD.build_POD(snapshots, tol = 0)
test_POD.plot_energy_histogram(relative = True)

total_energy = np.cumsum(test_POD.singular_values**2)[-1]


# test_POD.truncate_basis(5)

test_POD.truncate_basis(5)
truncated_energy = np.cumsum(test_POD.singular_values**2)[-1]
print( "Retained energy : ", truncated_energy / total_energy )

from reference import *
from utils import *

M,K = assembly.assemble_matrices(elements, h)
F = assembly.assemble_load(N, q, c)

test_POD.set_reduced_matrices(M, K, F)