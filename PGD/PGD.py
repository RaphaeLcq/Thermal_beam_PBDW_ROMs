import numpy as np
from reference.numerical_integration import build_trapezoidal_matrix
from reference.assembly import assemble_matrices
from reference.mesh import build_mesh
from config import c, q, L, n, T

class PGD():

    def __init__(self, spatial_grid, time_grid, parameter_grid):

        self.built = False
        
        self.N_PGD = None       

        self.spatial_grid = spatial_grid
        self.N = spatial_grid.shape[0]
        self.spatialMass = None

        self.time_grid = time_grid
        self.n_steps = time_grid.shape[0]
        self.timeMass = None

        self.parameter_grid = parameter_grid
        self.N_parameters = parameter_grid.shape[0]
        self.parameterMass = None

        self.X_list = None
        self.T_list = None
        self.Lbda_list = None

    def __alternate_direction(self, iter_max):

        X_n = np.ones(self.N+1, dtype = float)
        T_n = np.ones(self.n_steps + 1, dtype = float)
        Lbda_n = np.ones(self.N_parameters, dtype = float)

        return X_n, T_n, Lbda_n

    def build_PGD(self, tol, max_modes):

        self.built = False
        u = np.zeros( self.spatial_grid.shape[0] + 1, dtype = float)
        n = 0
        conv_criterion = tol + 1 

        self.X_list, self.T_list, self.Lbda_list = [], [], []

        _, h, elements = build_mesh(L, self.N)
        self.spatialMass, self.spatialStiffness = assemble_matrices(elements, h)
        self.timeMass = build_trapezoidal_matrix(self.time_grid)
        self

        while conv_criterion < tol and n < max_modes:

            X_n, T_n, Lbda_n = self.__alternate_direction(self, self.N, self.n_steps, self.N_parameters)

            T_n, normT = self.normalize(T_n, self.timeMass)
            X_n, normX = self.normalize(X_n, self.spatialMass)

            Lbda_n *= normT*normX

            self.__check_convergence()
        
        

    def __solve_FEM_problem(self, ):
        return None

    def __solve_ODE(self):

        return None

    def __set_linear_system(self):
        return None
    
    def __check_convergence(self):
        return None
    