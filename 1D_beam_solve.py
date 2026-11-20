
import numpy as np 
from config import alpha, c, k, q, L, N, T, n_steps, dt, t
from reference import *
from utils import *

## Build mesh
x, h, elements = mesh.build_mesh(L, N)

## Assemble FEM matrices
M,K = assembly.assemble_matrices(elements, h)
f = assembly.assemble_load(N, q, c)

## Solve
u_t = solver.implicit_euler(M, K, N, f, dt, n_steps, alpha)


### Post process
u_ref = reference_sol.ref_sol(x, t, q, k, alpha, L, 30)

plot_module.heat_map(x = x,t = t, u = u_t)
plot_module.heat_map(x = x, t = t, u = u_ref)

u_equilibrium = q/k * (x - L)



error = u_t[-1] - u_equilibrium

error_L2_squared = np.einsum('i,ij,j->', error, M, error)
error_L2 = np.sqrt(error_L2_squared)
print(error_L2)
