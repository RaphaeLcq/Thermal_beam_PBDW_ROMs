import numpy as np

def generate_paramer_grid(a, b, N_parameters):
    """
    Generate a parameter grid between a and b.

    Args:
        a (float): Starting value
        b (float): End value
        N (int): Number of steps
    
    Returns:
        parameter_grid(np.ndarray(N_parameters, float)): Grid of N parameters with values between a and b.        
    """

    return np.linspace(a,b,N_parameters)