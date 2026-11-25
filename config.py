"""
Findable parameters seciton 2.2 of Louis SCHULER PhD manuscript

"""

import numpy as np

# Physical parameters
c = 1
q = 1
L = 1



# Numerical parameters

## Spatial DOFs
N = 100

## Temporal DOFs
T = 1
n_steps = 200
dt = T / n_steps
t = np.linspace(0, T, n_steps+1)
