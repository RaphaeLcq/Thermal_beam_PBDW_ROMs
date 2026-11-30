import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)


import numpy as np
from reference.numerical_integration import build_integration_weights, compute_integral, normalize_weights, normalize_mass
from reference.assembly import assemble_matrices, assemble_load
from reference.mesh import build_mesh
from config import c, q, L, n_steps, dt, T, N

from solve_time import implicit_euler, build_D
from solve_parameter import build_Lbda
from solve_spatial import solve_spatial
class PGD():

    def __init__(self, spatial_grid, time_grid, parameter_grid):

        self.built = False
        
        self.N_PGD = None       

        self.spatial_grid = spatial_grid 
        self.N = spatial_grid.shape[0] - 1 # So that N represents the number of elements and N + 1 the number of modes
        self.spatialMass = None

        self.time_grid = time_grid
        self.n_steps = time_grid.shape[0] - 1 ## So that n_steps represents the number of steps after t_0
        self.timeWeights = None

        self.parameter_grid = parameter_grid
        self.N_parameters = parameter_grid.shape[0] # Number of parameter nodes
        self.parameterWeights = build_integration_weights(self.parameter_grid)

        self.X_list = None
        self.T_list = None
        self.Lbda_list = None

        self.timeDerivationMatrix = build_D(n_steps, dt)

        self.elements, self.h = build_mesh(L, N)
        self.M, self.K = assemble_matrices(self.elements, self.h)
        self.F = assemble_load(N, q, c)

    def __alternate_direction(self, adi_conv_tol, adi_iter_max):

        X_n = np.ones(self.N+1, dtype = float)
        T_n = np.ones(self.n_steps + 1, dtype = float)
        Lbda_n = np.ones(self.N_parameters, dtype = float)
        Lbda_old = np.ones(self.N_parameters, dtype = float)
        conv_criterion = adi_conv_tol + 1
        
        p = 1
        
        while conv_criterion > adi_conv_tol and p < adi_iter_max:
            
            Lbda_n = self.__solve_parameter(X_n, T_n)
            T_n = self.__solve_time(X_n, Lbda_n)
            X_n = self.__solve_spatial(T_n, Lbda_n)
            X_n, normX = normalize_mass(X_n, self.spatialMass)
            T_n, normT = normalize_weights(T_n, self.timeWeights)

            Lbda_n *= normX * normT

            conv_criterion = self.__check_convergence(Lbda_n - Lbda_old, Lbda_old)

            Lbda_old = Lbda_n.copy()
            p += 1

        return X_n, T_n, Lbda_n

            
    def build_PGD(self, conv_tol, max_modes, adi_conv_tol, adi_iter_max):

        self.built = False
        n = 0
        conv_criterion = conv_tol + 1 

        self.X_list, self.T_list, self.Lbda_list = [np.zeros(self.N + 1, dtype = float)], [np.zeros(self.n_steps + 1)], [np.zeros(self.N_parameters)]
        self.T_list[0][0] = 0.0
        _, h, elements = build_mesh(L, self.N)
        self.spatialMass, self.spatialStiffness = assemble_matrices(elements, h)
        self.timeWeights = build_integration_weights(self.time_grid)
        self.parameterWeights = build_integration_weights(self.parameter_grid)

        while conv_criterion > conv_tol and n < max_modes + 1:

            X_n, T_n, Lbda_n = self.__alternate_direction(self, adi_conv_tol, adi_iter_max)
            self.X_list.append(X_n)
            self.T_list.append(T_n)
            self.Lbda_list.append(Lbda_n)
            
            conv_criterion = self.__check_convergence(Lbda_n, self.Lbda_list[1])
            n += 1

        ## Discard the initial first value from the PGD modes
        self.X_list = self.X_list[1:]
        self.T_list = self.T_list[1:]
        self.Lbda_list = self.Lbda_list[1:]

        self.built = True
        self.N_PGD = n

        return conv_criterion

    def __solve_spatial(self, T_n, Lbda_n):
        return solve_spatial(
            T_n, Lbda_n,
            self.X_list, self.T_list, self.Lbda_list,
            self.spatialMass, self.spatialStiffness,
            self.timeDerivationMatrix, self.timeWeights,
            self.parameter_grid, self.parametersWeights,
            self.Q, self.g_t,
        )

    def __solve_time(self, X_n, Lbda_n):
        
        return implicit_euler(X_n, Lbda_n, self.X_list, self.T_list, self.Lbda_list, self.M, self.K, self.timeDerivationMatrix, self.parameter_grid,
                            self.self.parameterWeights, self.F, np.ones(self.n_steps, dtype = float) )

    def __solve_parameter(self, X, T):
        return build_Lbda(X, T, self.X_list, self.T_list, self.Lbda_list, self.M, self.K, self.timeDerivationMatrix, self.timeWeights, 
                          self.F, np.ones(self.n_steps, dtype = float), self.parameter_grid)
    
    def __check_convergence(self, lambda_new, lambda_old):

        norm_new = np.sqrt(compute_integral(lambda_new**2, self.parameterWeights))
        norm_old = np.sqrt(compute_integral(lambda_old**2, self.parameterWeights))

        return norm_new/norm_old
    