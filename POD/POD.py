import numpy as np
import scipy.linalg 


class POD:

    def __init__(self):
        self.reduced_K = None
        self.reduced_M = None
        self.reduced_F = None

        self.N_POD = 0
        self.basis = None          # Truncated spatial basis (Phi_r)
        self.singular_values = None
        self.built = False


    def build_POD(self, snapshots, tol=1e-12):
        """
        snapshots: matrix of shape (n_spatial_dofs, n_snapshots)
        """
        U, D, _ = scipy.linalg.svd(a=snapshots, full_matrices=False, compute_uv=True, check_finite=True)

        # Determine number of modes based on tolerance or energy
        # For example, filtering by singular value magnitude relative to the largest:
        energy_cumulative = np.cumsum(D**2) / np.sum(D**2)
        # Or using tol directly on normalized singular values:
        r = np.sum(D > tol * D[0])
        
        # Keep only the first r modes
        self.basis = U[:, :r]
        self.N_POD = r
        self.singular_values = D[:r]
        self.built = True
        
        print(f"POD Built: Reduced dimension from {U.shape[0]} down to {self.N_POD} modes.")


    def reconstruct_full_vector(self, reduced_vector):
        if not self.built:
            raise Exception("The POD model has not been built yet.")
        return self.basis @ reduced_vector


    def set_reduced_matrices(self, K, M, F):
        if not self.built:
            raise Exception("The POD model has not been built yet.")

        # Project onto the reduced basis (size: N_POD x N_POD)
        self.reduced_K = self.basis.T @ K @ self.basis
        self.reduced_M = self.basis.T @ M @ self.basis
        self.reduced_F = self.basis.T @ F 


    def solve_timestep(self, u_old, parameter, dt):
        reduced_A = dt * parameter * self.reduced_K + self.reduced_M
        reduced_RHS = dt * self.reduced_F + self.reduced_M @ u_old

        return np.linalg.solve(reduced_A, reduced_RHS)


    def approximate_timespace(self, parameter, n_steps, dt):
        if not self.built:
            raise Exception("The POD model has not been built yet.")

        # Initial condition in reduced coordinates (e.g., zero projection)
        u_init = np.zeros(self.N_POD, dtype=float)
        u_t = [u_init]
        
        u_current = u_init
        for timestep in range(n_steps):
            u_current = self.solve_timestep(u_current, parameter, dt)
            u_t.append(u_current)

        return np.array(u_t) # Returns the full trajectory across time steps