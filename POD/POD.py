import numpy as np
import scipy.linalg 
import matplotlib.pyplot as plt 

class POD:

    def __init__(self):
        """
        POD class that encapsulates the FEM approximation.

        """

        self.reduced_K = None
        self.reduced_M = None
        self.reduced_F = None

        self.N_POD = 0
        self.basis = None # Truncated spatial basis (Phi_r)
        self.singular_values = None
        self.built = False


    def build_POD(self, snapshots, tol=0):
        """ Build a POD with numerical error tolerance of tol for eigenvalues

        Args:
            snapshots (np.ndarray( (N + 1, N_parameters * (n_steps + 1)))): Snapshot matrix of the PDE solution for each parameter of the parameter grid and each timestep
            tol (float, optional): Tolerance for the discarded relative energy (sum of discarded sigma_i^2 / total energy). Must be >= 0. Defaults to 0 (keep every mode).
        """
        if tol < 0:
            raise Exception("The tolerance must be non-negative.")

        U, D, _ = scipy.linalg.svd(a=snapshots, full_matrices=False, compute_uv=True, check_finite=True)

        total_energy = np.sum(D**2)

        # remaining_energy[r] = energy discarded when keeping the first r modes
        remaining_energy = np.append(np.cumsum((D**2)[::-1])[::-1], 0.0) / total_energy

        r = max(np.where(remaining_energy <= tol)[0][0], 1)   # Keep at least one mode

        # Keep only the first r modes
        self.N_POD = r
        self.basis = U[:, :r]

        if ( np.linalg.norm(self.basis.T @ self.basis - np.diag(np.ones(r)), 'fro' ) > 1e-10 * np.linalg.norm(np.diag(np.ones(r)), 'fro' )):
            raise Exception("The POD basis is not orthonormal")
        
        
        self.singular_values = D[:r]
        self.built = True
        

    def truncate_basis(self, N, M = None, K = None, F = None):
        
        
        """ Truncate the POD basis to a given number of modes N. It is expected 1 <= N <= N_POD.
        If the matrices are not passed, the reduced matrices are invalidated: set_reduced_matrices must be called again.

        Args:
            N (int): New number of modes
            M (np.ndarray(N + 1, N + 1), optionnal): Mass matrix. Default set to None.
            K (np.ndarray(N + 1, N + 1), optionnal): Stiffness matrix. Default set to None.
            F (np.ndarray(N + 1, 1), optionnal): Source vector. Default set to None.

        Raises:
            Exception: The POD is not built yet.
            Exception: N is not between 1 and N_POD.
        """


        if not self.built:
            raise Exception ("The POD has not been built, truncation aborted.")
        if (N > self.N_POD):
            raise Exception ("Cannot truncate to more modes than the POD has currently cached.")
        if (N < 1):
            raise Exception ("Cannot truncate to less than one mode.")

        self.basis = self.basis[:, :N]
        self.N_POD = N
        self.singular_values = self.singular_values[:N]

        if M is None and K is None and F is None:
                
            # The reduced matrices were projected on the old basis, they are now stale
            self.reduced_K = None
            self.reduced_M = None
            self.reduced_F = None

        else:
            self.set_reduced_matrices(M, K, F)


    def reconstruct_full_vector(self, reduced_vector):
        """
        Returns the approximation of the POD reduced vector in the spatial space.

        Args:
            reduced_vector (np.ndarray(N_POD, dtype = float)): Reduced vector in the POD space with N_POD coefficients.

        Raises:
            Exception: POD must have been built beforehand.

        Returns:
            full_space_approximation (np.ndarray(N+1, dtype = float)): POD approximation in the full spatial space.
        """
        if not self.built:
            raise Exception("The POD model has not been built yet.")
        return self.basis @ reduced_vector

    def plot_energy_histogram(self, relative = True):
        """ Plot the energy histogram

        Args:
            relative (bool, optional): Whether to plot a relative energy histogram or the absolute energy. Defaults to True.
        """

        if relative : 
            energies = self.singular_values**2/self.singular_values[0]**2
            plt.plot(np.arange(0,self.N_POD), energies)
            plt.title("Relative energies with respect to the first mode")
            plt.yscale('log')
            plt.ylabel(r"$\lambda_i / \lambda_1 = \sigma_i^2 / \sigma_1^2$")
            plt.xlabel(r"mode index $i$")
            plt.grid()
            plt.show()
            plt.close()
        else :
            energies = self.singular_values**2
            plt.plot(np.arange(0,self.N_POD), energies)
            plt.title("Absolute energies of the modes")
            plt.yscale('log')
            plt.ylabel(r"$\lambda_i = \sigma_i^2$")
            plt.xlabel(r"mode index $i$")
            plt.grid()
            plt.show()
            plt.close()


    def set_reduced_matrices(self, M, K, F):
        """ Construct the reduced FEM matrices.

        Args:
            M (np.ndarray((N+1,N+1), float) : Mass matrix
            K (np.ndarray((N+1,N+1), float) : Stiffness matrix
            F (np.ndarray(N+1, float)): Thermal load in the RHS of the weak PDE

        Raises:
            Exception: POD must have been built beforehand.
        """
        if not self.built:
            raise Exception("The POD model has not been built yet.")

        # Project onto the reduced basis (size: N_POD x N_POD)
        self.reduced_K = self.basis.T @ K @ self.basis
        self.reduced_M = self.basis.T @ M @ self.basis
        self.reduced_F = self.basis.T @ F 


    def solve_timestep(self, u_old, parameter, dt):
        """ Implicit Euler step in the reduced space.

        Args:
            u_old (np.ndarray( N_POD, float) ): Reduced coefficients of the solution at the previous timestep
            parameter (float): Value of parameter alpha
            dt (float): Constant timestep

        Returns:
            u_new (np.ndarray( N_POD, float) ): Reduced coefficients of the solution at the new timestep
        """
        reduced_A = dt * parameter * self.reduced_K + self.reduced_M
        reduced_RHS = dt * self.reduced_F + self.reduced_M @ u_old

        return np.linalg.solve(reduced_A, reduced_RHS)


    def approximate_timespace(self, parameter, n_steps, dt):
        """ Build an approximation of the timespace solution for a given parameter.
        Assumes a zero initial condition and a time-independent load F.

        Args:
            parameter (float): Value of parameter alpha
            n_steps (int): Number of timesteps
            dt (float): Constant timestep

        Raises:
            Exception: POD must have been built beforehand.
            Exception: The reduced matrices must have been set beforehand.

        Returns:
            u_t (np.ndarray((n_steps+1, N+1), float) ): u_t[i] is the spatial coefficients of the solution $u$ at t = i * dt
        """
        if not self.built:
            raise Exception("The POD model has not been built yet.")
        if self.reduced_K is None or self.reduced_M is None or self.reduced_F is None:
            raise Exception("The reduced matrices have not been set (or were invalidated by a truncation).")

        # Initial condition in reduced coordinates (e.g., zero projection)
        u_init = np.zeros(self.N_POD, dtype=float)
        u_t = [u_init]
        
        u_current = u_init
        for timestep in range(n_steps):
            u_current = self.solve_timestep(u_current, parameter, dt)
            u_t.append(u_current)

        return np.array(u_t) @ self.basis.T