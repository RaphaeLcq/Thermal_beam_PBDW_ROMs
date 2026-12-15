import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.linalg import splu

class ImplicitPBDW:

    def __init__(self, innerProduct, Z_N, sensors):
        
        self.innerProduct = np.asarray(innerProduct, dtype=float)       # inner product of U
        self.factor = scipy.linalg.cho_factor(self.innerProduct)      # Cholesky factorization of the inner product
        self.Z = np.asarray(Z_N, dtype=float)              # Reduced basis
        self.sensors = np.asarray(sensors, dtype=float)    # (n_sensors, n_dofs)
        self.G = self.Z @ (self.innerProduct@ self.Z.T)              # Gram matrix

    def __stability_greedy(self, M_max, tol):
        
        chosen, history = [], [] # List of chosen sensors, history of inf_sup constants through the algorithm
        Q = np.empty((self.innerProduct.shape[0], 0)) # List of sensor Riesz representers
        target = self.Z[0] 

        while len(chosen) < M_max:
            i = self._argmax(target, chosen)
            chosen.append(i)
            q = scipy.linalg.cho_solve((self.factor,True), self.sensors[i]) # q = M^-1 ell 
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
        """
        chosen, history = list(chosen), []
        L = self.sensors                                  # (n_sensors, n_dofs)

        # ||R l||_U^2 = l(R l) for every sensor of the dictionary
        R = scipy.linalg.cho_solve((self.factor,True), L.T)      # (n_dofs, n_sensors)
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
        chosen, Q, betas = self.__stability_greedy(M_max, tol_stab)
        if len(chosen) < len(self.Z) or betas[-1] < 1e-10:
            raise RuntimeError("Stability stage failed: increase M_max")
        chosen, Q, errors = self.__approximation_greedy(Q, chosen, M_max)
        return chosen, Q, betas, errors

    def _argmax(self, func, chosen):
        values = np.abs(self.sensors @ func) ## Compute at once all the evaluation of the func at the sensors
        values[chosen] = -np.inf ## chosen sensors are set to -inf so they can't be selected 
        i = int(np.argmax(values))
        if values[i] <= 1e-14:
            raise RuntimeError("No remaining sensor sees this function")
        return i

    def _solve_infsup(self, Q, chosen):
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
        """y[m] = measurement of sensor chosen[m]."""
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

        # ============================================================
        # 1. Hilbert space and inner product
        # ============================================================
        # The reconstruction is performed in a discrete Hilbert space U.
        #
        # The inner product is represented by a symmetric positive
        # definite matrix H:
        #
        #       (u, v)_U = u.T @ H @ v
        #
        # By default, the PGD mass matrix is used.
        # Shape: (ndofs, ndofs)

        if innerProduct is None:
            self.innerProduct = PGD.M
        else:
            self.innerProduct = innerProduct

        # Cholesky factorization:
        #
        #       H = L @ L.T
        #
        # where L is lower triangular.
        # This allows efficient resolution of systems involving H,
        # without explicitly computing its inverse.
        #
        # Shape of factor: (ndofs, ndofs)

        self.factor = np.linalg.cholesky(self.innerProduct)

        # ============================================================
        # 2. Background space and measurement dictionary
        # ============================================================

        self.PGD = PGD
        self.M_sensors = M_sensors

        # Background approximation space:
        #
        #       Z_N = span{z_1, ..., z_N}
        #
        # The PGD spatial modes constitute the basis of this space.
        #
        # Z contains the basis vectors as rows.
        # Shape: (N, ndofs)

        self.Z = np.array(PGD.X_list)

        # Gram matrix of the background basis:
        #
        #       G_ij = (z_i, z_j)_U
        #
        #       G = Z H Z.T
        #
        # Shape: (N, N)
        #
        # Note: G is symmetric positive definite iff the background
        # basis vectors are linearly independent.

        self.G = self.Z @ (self.innerProduct@ self.Z.T)

        # Measurement dictionary:
        #
        # Each row represents one linear measurement functional:
        #
        #       l_i(u) = sensors[i] @ u
        #
        # Shape: (n_sensors, ndofs)

        self.sensors = np.asarray(sensors, dtype = float)

        # ============================================================
        # 3. Riesz representers of the measurement functionals
        # ============================================================
        #
        # By the Riesz representation theorem, each measurement
        # functional l_i admits a unique representer q_i in U such that:
        #
        #       l_i(v) = (q_i, v)_U,   for all v in U.
        #
        # In matrix form:
        #
        #       H q_i = l_i.T
        #
        # Hence:
        #
        #       q_i = H^{-1} l_i.T
        #
        # All Riesz representers are computed simultaneously.
        #
        # Q contains the representers as columns.
        # Shape: (ndofs, n_sensors)

        self.Q = scipy.linalg.cho_solve((self.factor,True), self.sensors.T)

        # Compute the additional quantities associated with
        # the Riesz representers (implementation defined below).
        self.__computeRieszRepresenters()


    def __stability_greedy(self, M_max, tol):

        # ============================================================
        # 4. Stability-oriented greedy selection
        # ============================================================
        #
        # The objective is to select measurements that maximize
        # the inf-sup stability constant:
        #
        #       beta(U_N, U_M)
        #
        # The greedy procedure searches for measurements that detect
        # the least observable direction of the background space.

        # Indices of selected sensors and evolution of the stability
        # constant throughout the greedy procedure.
        chosen, history = [], []

        # Initial target: first background basis vector.
        # The target will subsequently be replaced by the component
        # of the worst-case background function that is not captured
        # by the current measurement space.
        #
        # Shape: (ndofs,)

        target = self.Z[0]

        while len(chosen) < M_max:

            # Select the measurement with the largest absolute
            # evaluation on the current target:
            #
            #       i = argmax_j |l_j(target)|
            #
            # Previously selected sensors are excluded.

            i = self._argmax(target, chosen)
            chosen.append(i)

            # Compute the current inf-sup constant and the new target.
            #
            # beta measures the stability of the reconstruction.
            # target corresponds to the residual of the worst-case
            # background function after projection onto the
            # measurement space.
            #
            # beta is dimensionless.

            beta, target = self._solve_infsup(self.Q, chosen)
            history.append(beta)

            # Stop if:
            #   - the maximum number of sensors has been reached;
            #   - the prescribed stability threshold is satisfied.

            if len(chosen) >= M_max or beta >= tol:
                break

        return chosen, history


    def __approximation_greedy(self, chosen, M_max):

        # ============================================================
        # 5. Approximation-oriented greedy selection
        # ============================================================
        #
        # Unlike the stability greedy algorithm, this procedure
        # constructs a representative measurement dictionary.
        #
        # The objective is to select sensors whose Riesz
        # representers are as different as possible from those
        # already selected.
        #
        # This is a greedy approximation of the Riesz dictionary
        # in the Hilbert-space norm.

        if not chosen:
            raise ValueError("`chosen` must contain at least one initial sensor index.")

        chosen = list(chosen)
        history = []
        n_sensors = self.sensors.shape[0]

        # ------------------------------------------------------------
        # 5.1. Norms of all Riesz representers
        # ------------------------------------------------------------
        #
        # Recall:
        #
        #       q_i = H^{-1} l_i.T
        #
        # We compute all representers simultaneously.
        #
        # R[:, i] = q_i
        #
        # Shape: (ndofs, n_sensors)

        # ||R l||_U^2 = l(R l) for every sensor in the dictionary
        R = scipy.linalg.cho_solve((self.factor, True), self.sensors.T)

        # Squared Hilbert-space norms:
        #
        #       norm2[i] = ||q_i||_U^2
        #
        #       ||q_i||_U^2 = l_i(q_i)
        #
        # Shape: (n_sensors,)

        norm2 = np.sum(self.sensors.T * R, axis=0)

        # ------------------------------------------------------------
        # 5.2. Initial distances to the selected Riesz representers
        # ------------------------------------------------------------
        #
        # For two Riesz representers q_i and q_j:
        #
        #       ||q_i - q_j||_U^2
        #         = ||q_i||_U^2 + ||q_j||_U^2
        #           - 2(q_i, q_j)_U
        #
        # Using the Riesz property:
        #
        #       (q_i, q_j)_U = l_i(q_j)
        #
        #       = sensors[i] @ Q[:, j]
        #
        # d2[i,j] therefore stores the squared distance between
        # representers q_i and q_j.
        #
        # Shape: (n_sensors, number_of_chosen_sensors)

        # ||R(l - l_i)||^2 = ||R l||^2 + ||R l_i||^2 - 2 l(R l_i)
        # Assumes self.Q has shape (ndofs, n_sensors);
        d2 = norm2[:, None] + norm2[chosen] - 2.0 * (self.sensors @ self.Q[:, chosen])

        # For each candidate sensor, retain its minimum squared
        # distance to the currently selected representers:
        #
        #       dmin2[i] = min_{j in chosen} ||q_i - q_j||_U^2
        #
        # Shape: (n_sensors,)

        dmin2 = d2.min(axis=1)

        # Selected sensors cannot be selected again.
        dmin2[chosen] = -np.inf

        # Numerical tolerance for detecting representers that are
        # effectively identical to an already selected one.
        #
        # The tolerance is scaled by the largest squared norm
        # in the dictionary.

        tol2 = (1e-12 ** 2) * np.max(norm2)

        # ------------------------------------------------------------
        # 5.3. Greedy farthest-point selection
        # ------------------------------------------------------------

        while len(chosen) < min(M_max, n_sensors):

            # Select the representer that is farthest from the
            # currently selected set:
            #
            #       i = argmax_i min_{j in chosen} ||q_i-q_j||_U^2
            #
            # This is the farthest-point greedy algorithm.

            i = int(np.argmax(dmin2))

            # Stop if all remaining representers are sufficiently
            # close to an already selected representer.

            if dmin2[i] <= tol2:
                break

            # Store the approximation error in the Hilbert norm:
            #
            #       sqrt(dmin2[i])
            #
            # This is the distance of the newly selected representer
            # to its nearest previously selected representer.

            history.append(float(np.sqrt(max(dmin2[i], 0.0))))
            chosen.append(i)

            # Update the minimum distances using the newly selected
            # representer q_i.
            #
            #       d2_new[j] = ||q_j - q_i||_U^2
            #
            # The minimum distance is updated incrementally:
            #
            #       dmin2[j] = min(dmin2[j], d2_new[j])
            #
            # There is no need to recompute distances to all previously
            # selected representers.

            d2_new = norm2 + norm2[i] - 2.0 * (self.sensors @ R[:, i])
            dmin2 = np.minimum(dmin2, d2_new)

            # Exclude the newly selected sensor from future selections.
            dmin2[i] = -np.inf

        return chosen, history


    def _argmax(self, func, chosen):

        # ============================================================
        # 6. Greedy sensor selection for a given target function
        # ============================================================
        #
        # Select the measurement functional that has the largest
        # absolute response to the target function:
        #
        #       i = argmax_j |l_j(func)|
        #
        # This identifies the sensor that best detects the current
        # target direction.

        # Evaluate all measurement functionals simultaneously.
        #
        # sensors @ func:
        # Shape: (n_sensors,)
        #
        # Each entry corresponds to l_i(func).

        values = np.abs(self.sensors @ func)

        # Exclude already selected measurements.
        # Setting their values to -infinity guarantees that they
        # cannot be selected by np.argmax.

        values[chosen] = -np.inf

        # Index of the measurement with the largest response.

        i = int(np.argmax(values))

        # If the largest response is negligible, none of the remaining
        # measurements can detect the target function.
        #
        # This may indicate that the current measurement dictionary
        # is insufficient for the considered direction.

        if values[i] <= 1e-14:
            raise RuntimeError("No remaining sensor sees this function")

        return i


    def _solve_infsup(self, chosen):

        # ============================================================
        # 7. Computation of the inf-sup stability constant
        # ============================================================
        #
        # Given the selected measurements:
        #
        #       U_M = span{q_i : i in chosen}
        #
        # and the background approximation space:
        #
        #       U_N = span{z_1, ..., z_N},
        #
        # we seek the smallest inf-sup constant:
        #
        #       beta = inf_{w in U_N, ||w||_U=1}
        #              sup_{v in U_M, ||v||_U=1} (w,v)_U
        #
        # Equivalently:
        #
        #       beta = inf_{w in U_N, ||w||_U=1} ||P_{U_M} w||_U
        #
        # where P_{U_M} denotes the orthogonal projection onto
        # the measurement space.

        # ------------------------------------------------------------
        # 7.1. Gram matrix of the selected Riesz representers
        # ------------------------------------------------------------
        #
        #       A_ij = (q_i, q_j)_U
        #
        # Shape: (M, M), where M = len(chosen).
        #
        # A is symmetric positive definite if the selected
        # Riesz representers are linearly independent.

        A = self.Q[:, chosen].T @ (self.innerProduct@ self.Q[:, chosen])

        # ------------------------------------------------------------
        # 7.2. Coupling matrix between measurement and background bases
        # ------------------------------------------------------------
        #
        #       B_ij = (q_i, z_j)_U
        #
        # By the Riesz representation property:
        #
        #       (q_i, z_j)_U = l_i(z_j)
        #
        # Hence B contains the evaluations of the background
        # basis functions at the selected sensors.
        #
        # Shape: (M, N)

        B = self.Q[:, chosen].T @ self.innerProduct @ self.Z.T

        # ------------------------------------------------------------
        # 7.3. Matrix representation of the projected norm
        # ------------------------------------------------------------
        #
        # Consider an arbitrary background function:
        #
        #       w = Z.T @ z
        #
        # where z contains its expansion coefficients.
        #
        # Its orthogonal projection onto U_M is:
        #
        #       P_{U_M} w = Q_M A^{-1} B z
        #
        # where Q_M = Q[:, chosen].
        #
        # Its squared norm is therefore:
        #
        #       ||P_{U_M} w||_U^2
        #         = z.T B.T A^{-1} B z
        #
        # Consequently:
        #
        #       S = B.T A^{-1} B
        #
        # Shape: (N, N)
        #
        # The positive-definite solve avoids explicitly computing A^{-1}.

        S = B.T @ scipy.linalg.solve(A, B, assume_a="pos")

        # Enforce numerical symmetry.
        #
        # Theoretically, S is symmetric. Small asymmetries may arise
        # from floating-point operations and can affect symmetric
        # eigenvalue solvers.

        S = (S + S.T) / 2

        # ------------------------------------------------------------
        # 7.4. Generalized eigenvalue problem
        # ------------------------------------------------------------
        #
        # The inf-sup constant is obtained by minimizing:
        #
        #       beta^2 = min_{z != 0} (z.T S z)/(z.T G z)
        #
        # This is the generalized Rayleigh quotient associated with:
        #
        #       S z = lambda G z
        #
        # The smallest generalized eigenvalue is beta^2.
        #
        # Only the smallest eigenpair is requested.
        #
        # Shape:
        #   val: (1,)
        #   vec: (N, 1)

        val, vec = scipy.linalg.eigh(S, self.G, subset_by_index=[0, 0])

        # Generalized eigenvector associated with the smallest
        # eigenvalue: it identifies the least observable direction
        # in the background approximation space.
        #
        # Shape: (N,)

        z = vec[:, 0]

        # The inf-sup constant is the square root of the smallest
        # generalized eigenvalue.
        #
        # max(..., 0) protects against tiny negative eigenvalues
        # caused by floating-point round-off.

        beta = np.sqrt(max(val[0], 0.0))

        # ------------------------------------------------------------
        # 7.5. Worst-case function and its projection residual
        # ------------------------------------------------------------
        #
        # Reconstruct the worst-case background function:
        #
        #       w = Z.T @ z
        #
        # Shape: (ndofs,)
        #
        # This function corresponds to the smallest generalized
        # eigenvalue and is therefore the least observable direction.

        # part of the worst w that the current sensors miss
        w = self.Z.T @ z

        # Compute its orthogonal projection onto the measurement space:
        #
        #       v = Q_M A^{-1} B z
        #
        # Shape: (ndofs,)
        #
        # The coefficients A^{-1} B z are obtained by solving
        # a symmetric positive-definite linear system.

        v = self.Q[:, chosen] @ scipy.linalg.solve(A, B @ z, assume_a="pos")

        # The residual:
        #
        #       w - v = (I - P_{U_M}) w
        #
        # is orthogonal to the measurement space and represents
        # the component of the worst-case function that is not
        # captured by the selected measurements.
        #
        # This residual is used as the next target in the
        # stability-oriented greedy algorithm.

        return beta, w - v