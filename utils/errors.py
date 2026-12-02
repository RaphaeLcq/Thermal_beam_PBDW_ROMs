import numpy as np
from utils import numerical_integration

def L2_err(res, ref, weights, relative = False):
    """Returns the L2 error over a parameter

    Args:
        res (_type_): _description_
        ref (_type_): _description_
        weights (_type_): _description_
        relative (bool, optional): _description_. Defaults to False.

    Raises:
        Exception: _description_

    Returns:
        _type_: _description_
    """
    if relative :
        if np.all(ref == 0):
            raise Exception("Relative error with null reference value is not possible")

        return numerical_integration.compute_integral( np.power(res - ref,2), weights) / numerical_integration.compute_integral( ref**2, weights)

    else: 
        return numerical_integration.compute_integral( np.power(res - ref,2), weights)

def grid_err(res, ref, relative = False):


    if relative: 
        if np.allclose(res, 0., 1e-12):
            raise Exception("Relative error with null reference up to numerical precision is not possible")

        return np.where(ref != 0, (res - ref)**2 / ref**2, 0.0)
    else :
        return (ref-ref)**2
    