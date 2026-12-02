import numpy as np
from utils import numerical_integration


def L2_err(res, ref, weights, relative=False):

    err = numerical_integration.compute_integral(
        (res - ref)**2, weights
    )

    if relative:
        ref_norm = numerical_integration.compute_integral(
            ref**2, weights
        )

        if np.isclose(ref_norm, 0.0):
            raise ValueError("Relative error with null reference norm is not possible")

        return np.sqrt(err / ref_norm)

    return np.sqrt(err)


def L2_mass_err(res, ref, mass, relative=False):

    err = (res - ref)@ mass & (res - ref)

    if relative:
        ref_norm = ref @ mass @ ref 

        if np.isclose(ref_norm, 0.0):
            raise ValueError("Relative error with null reference norm is not possible")

        return np.sqrt(err / ref_norm)

    return np.sqrt(err)

def spatiotemporal_L2_err(res, ref, weights_x, weights_t, relative=False):

    # Spatial L2 error at each time step
    err_t = np.array([
        L2_err(res[i, :], ref[i, :], weights_x)
        for i in range(len(weights_t))
    ])

    # Spatiotemporal L2 error
    err = L2_err(err_t, np.zeros_like(err_t), weights_t)

    if relative:
        ref_t = np.array([
            L2_err(ref[i, :], np.zeros_like(ref[i, :]), weights_x)
            for i in range(len(weights_t))
        ])

        ref_norm = L2_err(ref_t, np.zeros_like(ref_t), weights_t)

        if np.isclose(ref_norm, 0.0):
            raise ValueError("Relative error with null reference value is not possible")

        return err / ref_norm

    return err

def grid_err(res, ref, relative=False):

    err = (res - ref)**2

    if relative:
        if np.allclose(ref, 0., atol=1e-12):
            raise ValueError("Relative error with null reference is not possible")

        relative_err = np.zeros_like(ref, dtype=float)

        np.divide(err, ref**2, out=relative_err, where=ref != 0)

        return relative_err

    return err