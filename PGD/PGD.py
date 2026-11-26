import numpy as np

class PGD():

    def __init__(self):

        self.built = False
        
        self.N_PGD = None       

        self.spatial_grid = None
        self.time_grid = None
        self.parameter_grid = None

    def __alternate_direction(self, N, n_steps, N_parameters):

        X = np.ones(N+1, dtype = float)
        T = np.ones(n_steps + 1, dtype = float)
        Lbda = np.ones(N_parameters, dtype = float)

        return None

    def __solve_FEM_problem(self, ):
        return None

    def __solve_ODE(self):
        return None

    def __set_linear_system(self):
        return None
    
    def __check_convergence(self):
        return None
    