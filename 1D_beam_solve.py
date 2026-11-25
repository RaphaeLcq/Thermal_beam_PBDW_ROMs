
import numpy as np 
from config import  c, q, L, N, T, n_steps, dt, t
from reference import *
from utils import *

def main():
    ## Build mesh
    x, h, elements = mesh.build_mesh(L, N)

    ## Assemble FEM matrices
    M,K = assembly.assemble_matrices(elements, h)

    alpha = 1.1e-1
    k = c * alpha

    f = assembly.assemble_load(N, q, c)
    ## Solve
    u_t = solver.implicit_euler(M, K, N, f, dt, n_steps, alpha)


    ### Post process
    u_ref = reference_sol.ref_sol(x, t, q, k, alpha, L, 50)

    plot_module.heat_map(x = x,t = t, u = u_ref)
    plot_module.heat_map(x = x,t = t, u = u_t)

    relative_error =  np.linalg.norm(u_t - u_ref, 'fro') / np.linalg.norm(u_ref, 'fro')
    print(relative_error)
    





if __name__ == "__main__":
    main()