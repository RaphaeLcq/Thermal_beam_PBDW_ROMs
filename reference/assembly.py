import numpy as np

def loc_stiff(h):
    """ Return the local stiffness of an element

    Args:
        h (float): Diameter of the element

    Returns:
        loc_stiff (np.ndarray(2,2)) : Local stiffness matrix of an element of diameter h
    """
    return 1/h * np.array([[1,-1],[-1,1]])

def loc_mass(h):
    """ Return the local mass of an element

    Args:
        h (float): Diameter of the element

    Returns:
        loc_stiff (np.ndarray(2,2)) : Local mass matrix of an element of diameter h
    """

    return h/6 * np.array([[2,1],[1,2]])


def assemble_matrices(elements, h):
    """ Assemble the FEM full matrices from the elements and the uniform step between them

    Args:
        elements (np.ndarray((N,2), int)): element[i] returns the elements seen by the i-th basis function
        h (float): Uniform spatial step

    Returns:
        M (np.ndarray((N+1,N+1), float) : Mass matrix
        K (np.ndarray((N+1,N+1), float) : Stiffness matrix
    """
    N = elements.shape[0]
    M = np.zeros((N+1,N+1), dtype = float)
    K = np.zeros((N+1,N+1), dtype = float)

    loc_mass_ij = loc_mass(h)
    loc_stiff_ij = loc_stiff(h)

    for ne, node in enumerate(elements):
        for loc_i in range(2):
            for loc_j in range(2):
                global_i,global_j = node[loc_i], node[loc_j]    
                M[global_i, global_j] += loc_mass_ij[loc_i,loc_j]
                K[global_i, global_j] += loc_stiff_ij[loc_i,loc_j]


    return M, K

def assemble_load(N, q, c):
    """ Assemble the load function for the RHS

    Args:
        N (int): Number of elements
        q (float): Heat flux
        c (float): Thermal capacity
        alpha (float) : Thermal diffusivity
    Returns:
        f (np.ndarray(N+1, float)): Thermal load in the RHS of the weak PDE
    """
    f = np.zeros(N+1)
    f[0] = q/c
    return f 