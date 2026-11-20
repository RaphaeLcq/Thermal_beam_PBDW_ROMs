import numpy as np


# Physical parameters
alpha = 1
c = 1
k = c * alpha 
q = 1
L = 1



# Numerical parameters

## Spatial DOFs
N = 50

## Temporal DOFs
T = 1
dt = 1e-2
n_steps = round(T/dt)
t = np.linspace(0, T, n_steps+1)
