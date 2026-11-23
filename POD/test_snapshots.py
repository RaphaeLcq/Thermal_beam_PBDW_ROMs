import build_snapshots
import os
import sys 

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

from config import alpha, c, k, q, L, N, T, n_steps, dt, t
from reference import mesh 

x, h, elements = mesh.build_mesh(L, N)
parameter_grid = build_snapshots.generate_paramer_grid(0,1,50)
snapshots = build_snapshots.generate_snapshots(parameter_grid, x, t, q, k)

from POD import POD 

test_POD = POD.POD()
test_POD.build_POD(snapshots)
test_POD.plot_energy_histogram(relative = False)