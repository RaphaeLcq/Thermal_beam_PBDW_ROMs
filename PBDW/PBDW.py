import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.linalg import splu

class ImplicitPBDW:

    def __init__(self, innerProduct, Z_N, sensors):
        """ Parameterized Background Data Weak class with POD background

        Args:
            innerProduct (np.ndarray(ndofs + 1, ndofs + 1)): Hilbert inner product matrix
            Z_N (np.ndarray(N, ndofs)): Reduced basis
            sensors (np.ndarray(n_sensors, ndofs)): Normalized sensors matrix. 
        """
        
        self.innerProduct = np.asarray(innerProduct, dtype=float)       # inner product of U
        self.factor = scipy.linalg.cho_factor(self.innerProduct)      # Cholesky factorization of the inner product
        self.Z = np.asarray(Z_N, dtype=float)              # Reduced basis
        self.sensors = np.asarray(sensors, dtype=float)    # (n_sensors, n_dofs)
        self.M_sensors = 0
        self.G = self.Z @ (self.innerProduct@ self.Z.T)              # Gram matrix

    def __stability_greedy(self, M_max, tol):
        """ Perform the stability greedy algorithm until the 
        stability constant is greater than tol

        Args:
            M_max (int): Max number of sensors
            tol (float): Tolerance of stability constant value. 
                        Break when the stability constant is greater.

        Returns:
            chosen (List(m)): List of selected sensors index
            Q (np.ndarray(m, ndofs)) Selected sensors Riesz representers
            history (List(m)) : History of computed stability constants
        """
        
        chosen, history = [], [] # List of chosen sensors, history of inf_sup constants through the algorithm
        Q = np.empty((self.innerProduct.shape[0], 0)) # List of sensor Riesz representers
        target = self.Z[0] 

        while len(chosen) < M_max:
            i = self._argmax(target, chosen)
            chosen.append(i)
            q = scipy.linalg.cho_solve(self.factor, self.sensors[i]) # q = M^-1 ell 
            Q = np.column_stack([Q, q])

            beta, target = self._solve_infsup(Q, chosen)
            history.append(beta)
            if len(chosen) >= M_max or beta >= tol:
                break

        return chosen, Q, history

    def __approximation_greedy(self, Q, chosen, M_max):
        """Lines 16-20: add the sensor farthest from those already chosen.

        Q holds the representers of `chosen` (at least one), column-wise.
        history[k] is the max-min distance reached by the k-th added sensor.


        Args:
            Q (np.ndarray(m, ndofs)) Selected sensors Riesz representers
            chosen (List(m)): List of selected sensors index
            M_max (int): Max number of sensors

        Returns:
            chosen (List(M_sensors)): List of selected sensors index
            Q (np.ndarray(M_sensors, ndofs)) Selected sensors Riesz representers
            history (List(M_sensors)) : History of computed sup distances in the dual space
        """
        chosen, history = list(chosen), []
        L = self.sensors                                  # (n_sensors, n_dofs)

        # ||R l||_U^2 = l(R l) for every sensor of the dictionary
        R = scipy.linalg.cho_solve(self.factor, L.T)      # (n_dofs, n_sensors)
        norm2 = np.sum(L.T * R, axis=0)

        # ||R(l - l_i)||^2 = ||R l||^2 + ||R l_i||^2 - 2 l(R l_i)
        d2 = norm2[:, None] + norm2[chosen] - 2 * (L @ Q)  # (n_sensors, m)
        dmin2 = d2.min(axis=1)                             # distance to nearest chosen
        dmin2[chosen] = -np.inf

        while len(chosen) < min(M_max, len(L)):
            i = int(np.argmax(dmin2))
            if dmin2[i] <= 1e-12 * norm2.max():            # only duplicates remain
                break
            history.append(np.sqrt(dmin2[i]))              # value at the argmax
            chosen.append(i)
            Q = np.column_stack([Q, R[:, i]])

            # only the distances to the new sensor need computing
            d2_new = norm2 + norm2[i] - 2 * (L @ R[:, i])
            dmin2 = np.minimum(dmin2, d2_new)
            dmin2[i] = -np.inf

        return chosen, Q, history

    def build(self, M_max, tol_stab):
        """ Build the PGD update space.

        Args:
            M_max (int): Max number of sensors
            tol_stab (float): Stability constant tolerance

        Raises:
            RuntimeError: The stability constant is 0

        Returns:
            chosen (List(M_sensors)): List of selected sensors index
            Q (np.ndarray(M_sensors, ndofs)) Selected sensors Riesz representers
            betas (List(m)) : History of computed stability constants
            errors (List(M_sensors)) : History of computed sup distances in the dual space
        """
        chosen, Q, betas = self.__stability_greedy(M_max, tol_stab)
        if len(chosen) < len(self.Z) or betas[-1] < 1e-10:
            raise RuntimeError("Stability stage failed: increase M_max")
        chosen, Q, errors = self.__approximation_greedy(Q, chosen, M_max)
        self.M_sensors = M_max
        return chosen, Q, betas, errors

    def _argmax(self, func, chosen):
        """ Compute the sensor with the maximum absolute value when observing func

        Args:
            func (np.ndarray(ndofs + 1,)): Spatial function
            chosen (List(M_sensors)): List of selected sensors indices

        Raises:
            RuntimeError: No sensor detects the function 

        Returns:
            i (int): Argmax |\ell(func)| where \ell is a not yet selected sensor
        """
        values = np.abs(self.sensors @ func) ## Compute at once all the evaluation of the func at the sensors
        values[chosen] = -np.inf ## chosen sensors are set to -inf so they can't be selected 
        i = int(np.argmax(values))
        if values[i] <= 1e-14:
            raise RuntimeError("No remaining sensor sees this function")
        return i

    def _solve_infsup(self, Q, chosen):
        """Compute the infsup stability constant for a given update space

        Args:
            Q (np.ndarray(m, ndofs)) Selected sensors Riesz representers
            chosen (List(m)): List of selected sensors index

        Returns:
            beta (float): Stability constant
            w - v (np.ndarray(ndofs + 1,)): Projection of the eigenvector in Z_N solving the infsup onto the update space U_m
        """
        A = Q.T @ (self.innerProduct@ Q)                # (q_i, q_j)_U
        B = self.sensors[chosen] @ self.Z.T   # (q_i, z_n)_U
        S = B.T @ scipy.linalg.solve(A, B, assume_a="pos") # A^-1 B projection onto U_M, norm(w)^2 = B^T  A^-T A A^-1 B = B^T A^-1 B since A symmetric
        S = (S + S.T) / 2 #To ensure symmetry regarding numerical errors

        val, vec = scipy.linalg.eigh(S, self.G, subset_by_index=[0, 0]) # Beta^2 = smallest eigenpair of S @ w = lbda G @ w 
        z = vec[:, 0]
        beta = np.sqrt(max(val[0], 0.0))

        # part of the worst w that the current sensors miss
        w = self.Z.T @ z
        v = Q @ scipy.linalg.solve(A, B @ z, assume_a="pos") 
        return beta, w - v

    def reconstruct(self, y, Q, chosen):
        """ Data assimilation of an observed value y 
            y[m] = measurement of sensor chosen[m].

        Args:
            y (np.ndarray(M_sensors, )): Observed field through the selected sensors
            Q (np.ndarray(m, ndofs)) Selected sensors Riesz representers
            chosen (List(m)): List of selected sensors index

        Returns:
            z_N (np.ndarray(ndofs + 1,)): Background reconstruction
            eta (np.ndarray(ndofs + 1, )): Bias projected onto R^(ndofs + 1)
        """
        A = Q.T @ (self.innerProduct @ Q)
        B = self.sensors[chosen] @ self.Z.T
        m, N = B.shape

        K = np.block([[A, B], [B.T, np.zeros((N, N))]])
        rhs = np.concatenate([y, np.zeros(N)])
        sol = scipy.linalg.solve(K, rhs, assume_a="sym")

        eta, z = sol[:m], sol[m:]
        return self.Z.T @ z, Q @ eta


############################################################################################################
############################################################################################################

class ExplicitPBDW():

    def __init__(self, PGD, M_sensors, sensors, innerProduct = None):
        """ 
        Parameterized Background Data Weak with PGD background.
        Explicit refers to the explicit relation between parameters and coefficients.

        Args:
            PGD (PGD class object): Background space
            M_sensors (int): Number of sensors
            sensors (np.ndarray(n_sensors, ndofs)): Normalized sensors matrix. 
            innerProduct (np.ndarray(ndofs + 1, ndofs + 1)): Hilbert inner product matrix
         """

        # Inner product matrix defining the Hilbert space norm
        if innerProduct is None:
            self.innerProduct = PGD.M  # (ndofs, ndofs)
        else:
            self.innerProduct = innerProduct  # (ndofs, ndofs)

        # Cholesky factorization: H = L @ L.T
        self.factor = np.linalg.cholesky(self.innerProduct)

        self.PGD = PGD
        self.M_sensors = M_sensors

        # Background basis: each row contains one spatial mode
        self.Z = np.array(PGD.X_list)  # (N, ndofs)

        # Gram matrix of the background basis in the chosen inner product
        self.G = self.Z @ (self.innerProduct@ self.Z.T)  # (N, N)

        # Measurement dictionary: one linear functional per row
        self.sensors = np.asarray(sensors, dtype = float)  # (n_sensors, ndofs)
        self.chosen = []

        # Riesz representers: Q[:, i] = H^{-1} @ sensors[i, :]
        self.Q = scipy.linalg.cho_solve((self.factor, True), self.sensors.T)  # (ndofs, n_sensors)

    def build(self, M_max, tol_stab):
        """ Build the PBDW update space.

        Args:
            M_max (int): Maximum number of sensors
            tol_stab (float): Tolerance of stability constant value. 
                        Break when the stability constant is greater.

        Raises:
            RuntimeError: _description_

        Raises:
            RuntimeError: The stability constant is 0

        Returns:
            chosen (List(M_sensors)): List of selected sensors index
            betas (List(m)) : History of computed stability constants
            errors (List(M_sensors)) : History of computed sup distances in the dual space
        """
        chosen, betas = self.__stability_greedy(M_max, tol_stab)
        if len(chosen) < len(self.Z) or betas[-1] < 1e-10:
            raise RuntimeError("Stability stage failed: increase M_max")
        chosen, errors = self.__approximation_greedy(chosen, M_max)
        self.chosen = chosen
        return chosen, betas, errors


    def __stability_greedy(self, M_max, tol):
        """ Perform the stability greedy algorithm until the 
        stability constant is greater than tol

        Args:
            M_max (int): Max number of sensors
            tol (float): Tolerance of stability constant value. 
                        Break when the stability constant is greater.

        Returns:
            chosen (List(m)): List of selected sensors index
            history (List(m)) : History of computed stability constants
        """

        # Selected sensor indices and inf-sup stability history
        chosen, history = [], []

        # Initial target: first background mode
        target = self.Z[0]

        while len(chosen) < M_max:

            # Select the sensor with the largest response to the target
            i = self._argmax(target, chosen)
            chosen.append(i)

            # Update the inf-sup constant and the least observable direction
            beta, target = self._solve_infsup(chosen)
            history.append(beta)

            # Stop when the stability threshold or sensor budget is reached
            if len(chosen) >= M_max or beta >= tol:
                break

        return chosen, history


    def __approximation_greedy(self, chosen, M_max):
        """
        
        Args:
            chosen (List(m)): List of selected sensors index
            M_max (int): Max number of sensors

        Returns:
            chosen (List(M_sensors)): List of selected sensors index
            history (List(M_sensors)) : History of computed sup distances in the dual space
        """

        if not chosen:
            raise ValueError("`chosen` must contain at least one initial sensor index.")

        chosen = list(chosen)
        history = []
        n_sensors = self.sensors.shape[0]

        # Compute all Riesz representers (one column per sensor)
        # and their squared Hilbert-space norms
        R = scipy.linalg.cho_solve((self.factor, True), self.sensors.T)  # (ndofs, n_sensors)
        norm2 = np.sum(self.sensors.T * R, axis=0)  # (n_sensors,)

        # Squared distances between every Riesz representer and
        # the initially selected representers
        # d2[i,j] = ||q_i - q_chosen[j]||_U^2
        d2 = norm2[:, None] + norm2[chosen] - 2.0 * (self.sensors @ self.Q[:, chosen])  # (n_sensors, m)

        # Minimum distance of each candidate to the selected set
        dmin2 = d2.min(axis=1)  # (n_sensors,)
        dmin2[chosen] = -np.inf

        # Squared numerical tolerance, scaled by the largest norm
        tol2 = (1e-12 ** 2) * np.max(norm2)

        while len(chosen) < min(M_max, n_sensors):

            # Select the candidate farthest from its nearest selected representer
            i = int(np.argmax(dmin2))
            if dmin2[i] <= tol2:
                break

            # Store the distance associated with the selected representer
            history.append(float(np.sqrt(max(dmin2[i], 0.0))))
            chosen.append(i)

            # Update minimum distances using only the newly selected representer
            d2_new = norm2 + norm2[i] - 2.0 * (self.sensors @ R[:, i])
            dmin2 = np.minimum(dmin2, d2_new)

            # Prevent selecting the same sensor again
            dmin2[i] = -np.inf

        return chosen, history


    def _argmax(self, func, chosen):
        """ Compute the sensor with the maximum absolute value when observing func

        Args:
            func (np.ndarray(ndofs + 1,)): Spatial function
            chosen (List(M_sensors)): List of selected sensors indices

        Raises:
            RuntimeError: No sensor detects the function 

        Returns:
            i (int): Argmax |\ell(func)| where \ell is a not yet selected sensor
        """

        # Evaluate the target function at all sensor locations
        values = np.abs(self.sensors @ func)  # (n_sensors,)

        # Exclude previously selected sensors
        values[chosen] = -np.inf

        # Index of the sensor with the largest absolute evaluation
        i = int(np.argmax(values))

        # Check whether any remaining sensor detects the target
        if values[i] <= 1e-14:
            raise RuntimeError("No remaining sensor sees this function")

        return i


    def _solve_infsup(self, chosen):
        """Compute the infsup stability constant for a given update space

        Args:
            chosen (List(m)): List of selected sensors index

        Returns:
            beta (float): Stability constant
            w - v (np.ndarray(ndofs + 1,)): Projection of the eigenvector in Z_N solving the infsup onto the update space U_m
        """

        # Gram matrix of the selected Riesz representers
        A = self.Q[:, chosen].T @ (self.innerProduct@ self.Q[:, chosen])  # (m, m)

        # Coupling matrix between selected representers and background modes
        B = self.Q[:, chosen].T @ self.innerProduct @ self.Z.T  # (m, N)

        # Matrix of squared norms of the orthogonal projections
        # of background functions onto the measurement space
        S = B.T @ scipy.linalg.solve(A, B, assume_a="pos")  # (N, N)

        # Restore exact symmetry against numerical round-off
        S = (S + S.T) / 2

        # Smallest generalized eigenpair: beta^2 and its associated direction
        val, vec = scipy.linalg.eigh(S, self.G, subset_by_index=[0, 0])

        z = vec[:, 0]

        # Inf-sup stability constant
        beta = np.sqrt(max(val[0], 0.0))

        # Worst-case background function associated with the smallest eigenvalue
        w = self.Z.T @ z

        # Orthogonal projection of the worst-case function onto the measurement space
        v = self.Q[:, chosen] @ scipy.linalg.solve(A, B @ z, assume_a="pos")

        # Unobserved component: used as the next greedy target
        return beta, w - v

    def observe(self, u_space):
        """ Observe a spatial function through selected sensors

        Args: 
            u_space (np.ndarray(ndofs + 1, )): Spatial function

        Returns:
            y (np.ndarray(M_sensors)): Observed spatial function through the vectors
        """

        return self.sensors[self.chosen] @ u_space

    def reconstruct(self, time_index, y, xi=0.):
        """ Data assimilation of an observed value y.
        Allows Adaptative PBDW.

        Args:
            time_index (int): Time at which y is observed 
            y (np.ndarray(M_sensors, )): Observed field through the selected sensors
            xi (float, optional): Regularization hyperparameter. Defaults to 0.

        Raises:
            RuntimeError: No sensor selection has been completed before.
            ValueError: Xi must be nonnegative
            ValueError: The observation vector contains nonfinite elements
            IndexError: The time index is not in the range of the problem
            ValueError: There are more observations than sensors
            RuntimeError: The observation residual contains nonfinite values, parameter identification cannot proceed.
            RuntimeError: The cost function contains nonfinite values, the parameter identification cannot proceed.

        Returns:
            u_background (np.ndarray(ndofs + 1, )): Background spatial vector
            eta (np.ndarray(ndofs + 1, )): Bias projected onto R^(ndofs + 1)
            j (int): index of the identified parameter 
            """

        if not self.chosen:
            raise RuntimeError("Build the sensor selection before reconstruction.")

        if not np.isfinite(xi) or xi < 0:
            raise ValueError("xi must be finite and non-negative.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values.")

        # Selected Riesz representers
        Q = self.Q[:, self.chosen]  # (ndofs, M)

        # Selected measurement functionals
        S = self.sensors[self.chosen]  # (M, ndofs)

        # Gram matrix of the selected Riesz representers
        A = Q.T @ self.innerProduct @ Q  # (M, M)

        # Stored PGD time and parameter factors
        T = np.stack(self.PGD.T_list)        # (N, n_times)
        Lbda = np.stack(self.PGD.Lbda_list)  # (N, n_parameters)
        Z = np.asarray(self.Z)               # (N, ndofs)
        N = len(Z)

        if not 0 <= time_index < T.shape[1]:
            raise IndexError("Invalid time_index.")

        y = np.asarray(y, dtype=float).reshape(-1)
        M = len(self.chosen)
        if y.size != M:
            raise ValueError("y must contain one measurement per selected sensor.")

        # PGD coefficients at this time only, for all parameters
        F = T[:, time_index, None] * Lbda    # (N, n_parameters)
        C = self.PGD.R[:N, :N] @ F           # (N, n_parameters)

        # Sensor readings of the basis functions
        SZ = S @ Z.T                         # (M, N)

        # One residual per column
        residuals = y[:, None] - SZ @ C      # (M, n_parameters)
        if not np.all(np.isfinite(residuals)):
            raise RuntimeError("Parameter identification failed.")
        
        # One factorization, many right-hand sides
        B = scipy.linalg.solve(
            A + M * xi * np.eye(M), residuals, assume_a="pos"
        )                                    # (M, n_parameters)

        # r_j^T b_j for each parameter j
        costs = np.sum(residuals * B, axis=0)

        if not np.all(np.isfinite(costs)):
            raise RuntimeError("Parameter identification failed.")

        j = int(np.nanargmin(costs))

        # Build the full fields only for the best parameter
        u_background = C[:, j] @ Z
        eta = Q @ B[:, j]

        return u_background, eta, j