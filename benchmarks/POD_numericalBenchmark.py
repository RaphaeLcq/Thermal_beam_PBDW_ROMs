import sys 
import os 

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)
import matplotlib.pyplot as plt
import numpy as np
from POD import build_snapshots


from config import  c, q, L, N, T, n_steps, dt, t
from reference import mesh 
from utils import *

x, h, elements = mesh.build_mesh(L, N)
parameter_grid = parameter_grid.generate_paramer_grid(8e-2,1.2e-1,2)
snapshots = build_snapshots.generate_snapshots(parameter_grid, x, t, q, c) # Shape (N+1, (n_steps + 1)*N_parameters)

from POD import POD 

test_POD = POD.POD()
test_POD.build_POD(snapshots, tol = 0) # Keep as much modes as max(N+1, n_steps * N_parameters) to showcase all the POD vectors.
test_POD.plot_energy_histogram(relative = True)

total_energy = np.cumsum(test_POD.singular_values**2)[-1]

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
uPOD_t = test_POD.approximate_timespace(parameter=alpha_test, n_steps = n_steps, dt = dt)
plot_module.heat_map(x = x,t = t, u = uPOD_t, title = "Space-time heatmap of the POD")

u_ref = reference_sol.ref_sol(x, t, q, c, alpha_test, L, 50)

plot_module.heat_map(x = x,t = t, u = u_ref)

print(test_POD.basis.shape)
firstModes = test_POD.basis[:, :3]
print(firstModes.shape)

fig, axs = plt.subplots(1,3, figsize = (16, 4) )
for i in range(3):
    axs[i].plot(x, firstModes[:,i])
    axs[i].set_xlabel(r'$x$ [m]')
    axs[i].set_ylabel(r'$\xi(x)$')
plt.show()
plt.close()

timeWeights = numerical_integration.build_integration_weights(t)
global_err = errors.spatiotemporal_L2_err(uPOD_t, u_ref, M, timeWeights, relative = True)

node_err = errors.grid_err(uPOD_t, u_ref, mass = M, relative = True)
plot_module.heat_map(x, t, node_err, title=f"Relative error of the POD, where the relative spacetime error = {100*global_err:.3}%", cmap = "Reds")
