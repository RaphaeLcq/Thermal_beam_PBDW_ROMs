import numpy as np
from utils import numerical_integration


def L2_err(res, ref, weights, relative=False):
    """ Compute the L2 error with given quadrature weights

    Args:
        res (np.ndarray(N,)): Numerical result
        ref (np.ndarray(N,)): Reference 
        weights (np.ndarray(N,)): Quadrature weights
        relative (bool, optional): Whether the L2 error is relative (True) or absolute (False). Defaults to False.

    Raises:
        ValueError: Trying to compute the relative error of a null reference.

    Returns:
        err (float) : L2 error with given quadrature weights 
    """

    err = numerical_integration.compute_integral((res - ref)**2, weights)

    if relative:
        ref_norm = numerical_integration.compute_integral(ref**2, weights)

        if np.isclose(ref_norm, 0.0):
            raise ValueError("Relative error with null reference norm is not possible")

        return np.sqrt(err / ref_norm)

    return np.sqrt(err)


def L2_mass_err(res, ref, mass, relative=False):
    """ Compute the L2 error with the inner product given by the mass matrix.

    Args:
        res (np.ndarray(N,)): Numerical result
        ref (np.ndarray(N,)): Reference 
        mass (np.ndarray(N,N)): Mass matrix
        relative (bool, optional): Whether the L2 error is relative (True) or absolute (False). Defaults to False.

    Raises:
        ValueError: Trying to compute the relative error of a null reference.

    Returns:
        err (float) : L2 error with given quadrature weights 
    """

    err = (res - ref) @ mass @ (res - ref)

    if relative:
        ref_norm = ref @ mass @ ref 

        if np.isclose(ref_norm, 0.0):
            raise ValueError("Relative error with null reference norm is not possible")

        return np.sqrt(err / ref_norm)

    return np.sqrt(err)

def spatiotemporal_L2_err(res, ref, mass, weights_t, relative=False):
    """ Compute the L2 error in space and time of a trajectory 

    Args:
        res (np.ndarray(N_t, N)): Numerical result
        ref (np.ndarray(N_t, N)): Reference 
        mass (np.ndarray(N,N)): Mass matrix
        weights_t (np.ndarray(N_t,)): _description_
        relative (bool, optional): Whether the L2 error is relative (True) or absolute (False). Defaults to False.

    Raises:
        ValueError: Trying to compute the relative error of a null reference.

    Returns:
        err (float) : L2 error in spacetime 
    """

    # Spatial L2 error at each time step
    err_t = np.array([
        L2_mass_err(res[i, :], ref[i, :], mass)
        for i in range(len(weights_t))
    ])

    # Spatiotemporal L2 error
    err = L2_err(err_t, np.zeros_like(err_t), weights_t)

    if relative:
        ref_t = np.array([
            L2_mass_err(ref[i, :], np.zeros_like(ref[i, :]), mass)
            for i in range(len(weights_t))
        ])

        ref_norm = L2_err(ref_t, np.zeros_like(ref_t), weights_t)

        if np.isclose(ref_norm, 0.0):
            raise ValueError("Relative error with null reference value is not possible")

        return err / ref_norm

    return err

def grid_err(res, ref, mass, relative=False):
    """_summary_

    Args:
        res (np.ndarray(N_t, N)): Numerical result
        ref (np.ndarray(N_t, N)): Reference 
        mass (np.ndarray(N,N)): Mass matrix
        relative (bool, optional): Whether the L2 error is relative (True) or absolute (False). Defaults to False.
                                    Here the ratio is made with respect to the space error 

    Returns:
        err (np.ndarray(N_t, N)): Pointwise error in each element and timestep.
    """

    err = (res - ref)**2

    if relative:
        err_t = np.array([
            L2_mass_err(res[i, :], ref[i, :], mass)
            for i in range(len(ref[0,:]))
        ])

        relative_err = err/err_t
        
        return relative_err

    return err