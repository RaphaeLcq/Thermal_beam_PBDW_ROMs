import numpy as np

def implicit_euler():
    return None


def reduced_derivate_matrix(n_steps, dt):

    return (np.eye(n_steps, n_steps) - np.eye(n_steps, n_steps, k = -1))/dt
