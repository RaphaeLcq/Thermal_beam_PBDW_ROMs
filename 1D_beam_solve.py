
import numpy as np 
from config import alpha, c, k, q, L, N, T, n_steps, dt, t
from reference import *
from utils import *

def main():
    ## Build mesh
    x, h, elements = mesh.build_mesh(L, N)

    ## Assemble FEM matrices
    M,K = assembly.assemble_matrices(elements, h)
    f = assembly.assemble_load(N, q, c)

    ## Solve
    u_t = solver.implicit_euler(M, K, N, f, dt, n_steps, alpha)


    ### Post process
    u_ref = reference_sol.ref_sol(x, t, q, k, alpha, L, 50)

    plot_module.heat_map(x = x,t = t, u = (u_t - u_ref)/np.linalg.norm(u_ref,2))
    plot_module.plot_space_variations(int(n_steps/2), x, u_t)
    plot_module.probe_time(int(N/2), t, u_t)

    u_equilibrium = q/k * (x - L)



    error = u_t[-1] - u_equilibrium
    relative_error = (
        np.linalg.norm(u_t - u_ref, 'fro')
        / np.linalg.norm(u_ref, 'fro')
    )
    plot_module.heat_map(x = x,t = t, u = relative_error)

    error_L2_squared = np.einsum('i,ij,j->', error, M, error)
    error_L2 = np.sqrt(error_L2_squared)
    print(error_L2)

if __name__ == "__main__":
    main()