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
        self.basis = None          # Truncated spatial basis (Phi_r)
        self.singular_values = None
        self.built = False


    def build_POD(self, snapshots, tol=1e-12):
        """ Build a POD with numerical error tolerance of tol for eigenvalues

        Args:
            snapshots (np.ndarray( (N_parameters, n_steps + 1, N + 1))): Snapshot matrix of the PDE solution for each parameters of the parameter grid
            tol (_type_, optional): Tolerance for relative norm of the modes wrt the 1st mode. Defaults to 1e-12 ~ 1e-6 in 2-norm.
        """
        U, D, _ = scipy.linalg.svd(a=snapshots, full_matrices=False, compute_uv=True, check_finite=True)

        exceeded_indices = np.where(D**2 < D[0]**2 * tol)[0]
        
        if len(exceeded_indices) > 0:
            # Grab the FIRST index where this condition becomes true
            r = exceeded_indices[0]
        else:
            # Fallback if no singular value drops below the tolerance
            r = len(D)

        self.N_POD = r
        print(f"POD Built: Reduced dimension from {U.shape[0]} down to {self.N_POD} modes.")

        # Keep only the first r modes
        self.basis = U[:, :r]

        if ( np.linalg.norm(self.basis.T @ self.basis - np.diag(np.ones(r)), 'fro' ) > 1e-14 * np.linalg.norm(np.diag(np.ones(r)), 'fro' )):
            raise Exception("The POD basis is not orthon    ormal")
        
        
        self.singular_values = D[:r]
        self.built = True
        

    def truncate_basis(self, N):

        if not self.built:
            raise Exception ("The POD has not been built, truncation aborted.")
        if (N > self.N_POD):
            raise Exception ("Cannot truncate to more modes than the POD has currently cached.")

        self.basis = self.basis[:, :N]
        self.N_POD = N
        self.singular_values = self.singular_values[:N]


    def reconstruct_full_vector(self, reduced_vector):
        """
        Returns the approximation of the POD reduced vector in the spatial space.

        Args:
            reduced_vector (np.ndarray(N_POD, dtype = float)): Reduced vector in the POD space with N_POD coefficients.

        Raises:
            Exception: POD must have been built beforehand.

        Returns:
            full_space_approximation : POD approximation in the full spacetime space.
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
            energies = self.singular_values/self.singular_values[0]
            plt.plot(np.arange(0,self.N_POD), energies)
            plt.title("Relative energies with respect to the first mode")
            plt.yscale('log')
            plt.ylabel(r"$\lambda_i / \lambda_1$")
            plt.xlabel(r"$i$-th mode relative energy")
            plt.grid()
            plt.show()
            plt.close()
        else :
            energies = self.singular_values
            plt.plot(np.arange(0,self.N_POD), energies)
            plt.title("Absolute energies with respect to the first mode"    )
            plt.yscale('log')
            plt.ylabel(r"$\lambda_i$")
            plt.xlabel(r"$i$-th mode energy")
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
        """_summary_

        Args:
            u_old (_type_): _description_
            parameter (_type_): _description_
            dt (_type_): _description_

        Returns:
            _type_: _description_
        """
        reduced_A = dt * parameter * self.reduced_K + self.reduced_M
        reduced_RHS = dt * self.reduced_F + self.reduced_M @ u_old

        return np.linalg.solve(reduced_A, reduced_RHS)


    def approximate_timespace(self, parameter, n_steps, dt):
        """ Build an approximation of the timespace solution for a given parameter.

        Args:
            parameter (_type_): _description_
            n_steps (_type_): _description_
            dt (_type_): _description_

        Raises:
            Exception: POD must have been built beforehand.

        Returns:
            u_t : Full trajectory across time steps
        """
        if not self.built:
            raise Exception("The POD model has not been built yet.")

        # Initial condition in reduced coordinates (e.g., zero projection)
        u_init = np.zeros(self.N_POD, dtype=float)
        u_t = [u_init]
        
        u_current = u_init
        for timestep in range(n_steps):
            u_current = self.solve_timestep(u_current, parameter, dt)
            u_t.append(u_current)

        return np.array(u_t)