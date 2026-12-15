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

        if innerProduct is None:
            self.innerProduct = PGD.M # (ndofs, ndofs)
        else:
            self.innerProduct = innerProduct # (ndofs, ndofs)
        self.factor = np.linalg.cholesky(self.innerProduct) #Cholesky representation of the inner product

        self.PGD = PGD 
        self.M_sensors = M_sensors

        self.Z = np.array(PGD.X_list) # (N, ndofs)
        self.G = self.Z @ (self.innerProduct@ self.Z.T)  # Gram matrix
        self.sensors = np.asarray(sensors, dtype = float) # (n_sensors, ndofs)

        self.Q = scipy.linalg.cho_solve(self.factor, self.sensors.T) # (ndofs, n_sensors)
        self.__computeRieszRepresenters()


    def __stability_greedy(self, M_max, tol):
        
        chosen, history = [], [] # List of chosen sensors, history of inf_sup constants through the algorithm
        target = self.Z[0] 

        while len(chosen) < M_max:
            i = self._argmax(target, chosen)
            chosen.append(i)

            beta, target = self._solve_infsup(self.Q, chosen)
            history.append(beta)
            if len(chosen) >= M_max or beta >= tol:
                break

        return chosen, history

    def __approximation_greedy(self, chosen, M_max):
        """Lines 16-20: add the sensor farthest from those already chosen.

        Q holds the representers of `chosen` (at least one), column-wise.
        history[k] is the max-min distance reached by the k-th added sensor.
        """
        chosen, history = list(chosen), []
        # ||R l||_U^2 = l(R l) for every sensor of the dictionary
        R = scipy.linalg.cho_solve(self.factor, self.sensors.T)      # (n_dofs, n_sensors)
        norm2 = np.sum(self.sensors.T * R, axis=0)

        # ||R(l - l_i)||^2 = ||R l||^2 + ||R l_i||^2 - 2 l(R l_i)
        d2 = norm2[:, None] + norm2[chosen] - 2 * (self.sensors @ self.Q[:,chosen])  # (n_sensors, m)
        dmin2 = d2.min(axis=1)                             # distance to nearest chosen
        dmin2[chosen] = -np.inf

        while len(chosen) < min(M_max, len(L)):
            i = int(np.argmax(dmin2))
            if dmin2[i] <= 1e-12 * norm2.max():            # only duplicates remain
                break
            history.append(np.sqrt(dmin2[i]))              # value at the argmax
            chosen.append(i)

            # only the distances to the new sensor need computing
            d2_new = norm2 + norm2[i] - 2 * (self.sensors @ R[:, i])
            dmin2 = np.minimum(dmin2, d2_new)
            dmin2[i] = -np.inf

        return chosen, history
        
    def _argmax(self, func, chosen):
        
        values = np.abs(self.sensors @ func) ## Compute at once all the evaluation of the func at the sensors
        values[chosen] = -np.inf ## chosen sensors are set to -inf so they can't be selected 
        i = int(np.argmax(values))
        if values[i] <= 1e-14:
            raise RuntimeError("No remaining sensor sees this function")
        return i

    def _solve_infsup(self, chosen):

        A = self.Q[:, chosen].T @ (self.innerProduct@ self.Q[:, chosen])  # (q_i, q_j)_U
        B = self.Q[:, chosen].T @ self.innerProduct @ self.Z.T   # (q_i, z_n)_U
        S = B.T @ scipy.linalg.solve(A, B, assume_a="pos") # A^-1 B projection onto U_M, norm(w)^2 = B^T  A^-T A A^-1 B = B^T A^-1 B since A symmetric
        S = (S + S.T) / 2 #To ensure symmetry regarding numerical errors

        val, vec = scipy.linalg.eigh(S, self.G, subset_by_index=[0, 0]) # Beta^2 = smallest eigenpair of S @ w = lbda G @ w 
        z = vec[:, 0]
        beta = np.sqrt(max(val[0], 0.0))

        # part of the worst w that the current sensors miss
        w = self.Z.T @ z
        v = self.Q[:, chosen] @ scipy.linalg.solve(A, B @ z, assume_a="pos") 
        return beta, w - v
