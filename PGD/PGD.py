import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import scipy
from utils.numerical_integration import build_integration_weights, compute_integral, normalize_weights, normalize_mass
from reference.assembly import assemble_matrices, assemble_load
from reference.mesh import build_mesh
from config import c, q, L, n_steps, dt, T, N

from PGD.solve_time import implicit_euler, build_D
from PGD.solve_parameter import build_Lbda
from PGD.solve_spatial import solve_spatial

class PGD():

    def __init__(self, spatial_grid, h, elements, time_grid, parameter_grid):


        self.built = False

        self.orthonormalized = False
        self.R = None

        self.N_PGD = None
        self.X_list = None
        self.T_list = None
        self.Lbda_list = None

        self.spatial_grid = spatial_grid
        self.h = h
        self.elements = elements
        self.N = spatial_grid.shape[0] - 1

        self.time_grid = time_grid
        self.n_steps = time_grid.shape[0] - 1
        self.timeWeights = build_integration_weights(self.time_grid)

        self.parameter_grid = parameter_grid
        self.N_parameters = parameter_grid.shape[0]
        self.parameterWeights = build_integration_weights(
            self.parameter_grid
        )

        self.timeDerivationMatrix = build_D(n_steps, dt)
        self.M, self.K = assemble_matrices(self.elements, self.h)
        self.F = assemble_load(N, q, c)

        self.criteron_history = []


    def __alternate_direction(self, adi_conv_tol, adi_iter_max):

        X_n = np.ones(self.N+1, dtype = float)
        T_n = np.ones(self.n_steps + 1, dtype = float)
        Lbda_n = np.ones(self.N_parameters, dtype = float)
        T_old = np.ones(self.n_steps + 1, dtype = float)
        conv_criterion = adi_conv_tol + 1
        
        p = 0
        
        while conv_criterion > adi_conv_tol and p < adi_iter_max :
            
            T_n = self.__solve_time(X_n, Lbda_n)
            Lbda_n = self.__solve_parameter(X_n, T_n)
            Lbda_n, _ = normalize_weights(Lbda_n, self.parameterWeights)
            X_n = self.__solve_spatial(T_n, Lbda_n)
            X_n, _ = normalize_mass(X_n, self.M)

            conv_criterion = self.__check_convergence(T_n - T_old, T_old)
            T_old = T_n.copy()
            p += 1

        return X_n, T_n, Lbda_n

            
    def build_PGD(self, conv_tol, max_modes, adi_conv_tol, adi_iter_max):

        self.built = False
        n = 0
        conv_criterion = conv_tol + 1 

        self.X_list, self.T_list, self.Lbda_list = [np.zeros(self.N + 1, dtype = float)], [np.zeros(self.n_steps + 1)], [np.zeros(self.N_parameters)]
        self.T_list[0][0] = 0.0

        while conv_criterion > conv_tol and n < max_modes :

            X_n, T_n, Lbda_n = self.__alternate_direction(adi_conv_tol, adi_iter_max)
            self.X_list.append(X_n)
            self.T_list.append(T_n)
            self.Lbda_list.append(Lbda_n)
            
            conv_criterion = self.__check_convergence(T_n, self.T_list[1])
            self.criteron_history.append(conv_criterion)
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
            self.M, self.K,
            self.timeDerivationMatrix, self.timeWeights,
            self.parameter_grid, self.parameterWeights,
            self.F, np.ones(n_steps, dtype = float),
            dirichlet_dofs=np.array([self.N])
        )

    def __solve_time(self, X_n, Lbda_n):
        
        return implicit_euler(X_n, Lbda_n, self.X_list, self.T_list, self.Lbda_list, self.M, self.K, self.timeDerivationMatrix, self.parameter_grid,
                            self.parameterWeights, self.F, np.ones(self.n_steps, dtype = float) )

    def __solve_parameter(self, X, T):

        return build_Lbda(X, T, self.X_list, self.T_list, self.Lbda_list, self.M, self.K, self.timeDerivationMatrix, self.timeWeights, 
                          self.F, np.ones(self.n_steps, dtype = float), self.parameter_grid)
    
    def __check_convergence(self, T_new, T_old):
        norm_new = np.sqrt(
            compute_integral(T_new**2, self.timeWeights)
        )
        norm_old = np.sqrt(
            compute_integral(T_old**2, self.timeWeights)
        )

        if norm_old == 0.0:
            raise ValueError("Cannot compute relative convergence with a zero reference norm.")

        return norm_new / norm_old    


    def __stack_modes(self):
        """ Stack the modes: Xmat (k, N+1), Tmat (k, n_steps+1), Lmat (k, N_parameters). """
        return np.stack(self.X_list), np.stack(self.T_list), np.stack(self.Lbda_list)

    def reconstruct_one_value(self, space_index, time_index, parameter_index):
        """ u(x_i, t_j, alpha_l) = sum_k X_k[i] T_k[j] Lbda_k[l].
            The indices can be ints or arrays of ints (broadcast together). """

        Xmat, Tmat, Lmat = self.__stack_modes()

        if not self.orthonormalized:
            return np.einsum('k...,k...,k...->...',
                         Xmat[:, space_index], Tmat[:, time_index], Lmat[:, parameter_index])
        alpha = np.einsum(
            'ki,i...,i...->k...',
            self.R,
            Tmat[:, time_index],
            Lmat[:, parameter_index]
        )

        return np.einsum('k...,k->...', Xmat[:, space_index], alpha)

    def reconstruct_spacetime_trajectory(self, parameter_index):
        """ Returns u[j, i] = u(x_i, t_j, alpha_l) of shape (n_steps + 1, N + 1),
            the same layout as POD.approximate_timespace. """

        Xmat, Tmat, Lmat = self.__stack_modes()

        if not self.orthonormalized:
            
            return (Tmat.T * Lmat[:, parameter_index]) @ Xmat

        alpha = self.R @ (Tmat * Lmat[:, parameter_index, None])

        return alpha.T @ Xmat

    def reconstruct_full_solution(self):
        """ Full tensor u[l, j, i] of shape (N_parameters, n_steps + 1, N + 1). """

        Xmat, Tmat, Lmat = self.__stack_modes()
        
        if not self.orthonormalized:
            
            return np.einsum('kl,kj,ki->lji', Lmat, Tmat, Xmat, optimize=True)

        alpha = np.einsum('ki,ij,il->kjl', self.R, Tmat, Lmat)

        return np.einsum('kjl,ki->lji', alpha, Xmat, optimize=True)

    def orthonormalize(self):

        if not self.built:
            raise Exception(
                "The orthonormalization of the PGD must be done "
                "after spatial mode reconstructions"
            )

        L = np.linalg.cholesky(self.M)

        A = np.column_stack(self.X_list)

        Q, self.R = scipy.linalg.qr(L.T @ A, mode="economic")

        self.X_list = scipy.linalg.solve_triangular(L.T, Q, lower=False).T
        self.orthonormalized = True