import numpy as np
import utils.reference_sol

def parameter_test(parameter_grid):
    """_summary_

    Args:
        parameter_grid (_type_): _description_
    """


def generate_paramer_grid(a, b, N):
    """
    Generate a parameter grid between a and b.

    Args:
        a (float): Starting value
        b (float): End value
        N (int): Number of steps
    """

    return np.linspace(a,b,N)