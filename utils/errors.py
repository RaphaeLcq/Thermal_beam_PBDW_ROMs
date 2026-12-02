import numpy as np
from utils import numerical_integration

def L2_err(res, ref, weights, relative = False):
    if relative :
        if np.all(ref == 0):
            raise Exception("Relative error with null reference value is not possible")

        return numerical_integration.compute_integral( np.power(res - ref,2), weights) / numerical_integration.compute_integral( ref**2, weights)

    else: 
        return numerical_integration.compute_integral( np.power(res - ref,2), weights)

def 