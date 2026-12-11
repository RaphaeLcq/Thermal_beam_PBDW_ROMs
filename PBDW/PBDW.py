import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.linalg import splu

class ImplicitPBDW:

    def __init__(self, massMatrix, Z_N, sensors):
        
        self.M = np.asarray(massMatrix, dtype=float)       # inner product of U
        self.factor = scipy.linalg.cho_factor(self.M)      # Cholesky factorization of M
        self.Z = np.asarray(Z_N, dtype=float)              # Reduced basis
        self.sensors = np.asarray(sensors, dtype=float)    # (n_sensors, n_dofs)
        self.G = self.Z @ (self.M @ self.Z.T)              # Gram matrix

    def stability_greedy(self, M_max, tol):
        
        chosen, history = [], [] # List of chosen sensors, history of inf_sup constants through the algorithm
        Q = np.empty((self.M.shape[0], 0)) # List of sensor Riesz representers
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

    def approximation_greedy(self, snapshots, Q, chosen, M_max, tol):
        """snapshots: (n_snap, n_dofs). Continues from the stability stage."""
        U = np.asarray(snapshots, dtype=float).T          # (n_dofs, n_snap)
        scale = np.sqrt(np.sum(U * (self.M @ U), axis=0)).max()
        chosen, history = list(chosen), []
        N = len(self.Z)

        while True:
            # PBDW reconstruction of all snapshots at once
            A = Q.T @ (self.M @ Q)
            B = self.sensors[chosen] @ self.Z.T
            K = np.block([[A, B], [B.T, np.zeros((N, N))]])
            Y = self.sensors[chosen] @ U
            rhs = np.vstack([Y, np.zeros((N, U.shape[1]))])
            sol = scipy.linalg.solve(K, rhs, assume_a="sym")
            m = len(chosen)
            E = U - (Q @ sol[:m] + self.Z.T @ sol[m:])

            errors = np.sqrt(np.maximum(np.sum(E * (self.M @ E), axis=0), 0)) / scale
            worst = int(np.argmax(errors))
            history.append(errors[worst])
            if errors[worst] <= tol or m >= M_max:
                break

            i = self._argmax(E[:, worst], chosen)
            chosen.append(i)
            q = scipy.linalg.cho_solve(self.factor, self.sensors[i])
            Q = np.column_stack([Q, q])

        return chosen, Q, history

    def build(self, snapshots, M_max, tol_stab, tol_app):
        chosen, Q, betas = self.stability_greedy(M_max, tol_stab)
        if len(chosen) < len(self.Z) or betas[-1] < 1e-10:
            raise RuntimeError("Stability stage failed: increase M_max")
        chosen, Q, errors = self.approximation_greedy(snapshots, Q, chosen, M_max, tol_app)
        return chosen, Q, betas, errors

    def _argmax(self, func, chosen):
        values = np.abs(self.sensors @ func) ## Compute at once all the evaluation of the func at the sensors
        values[chosen] = -np.inf ## chosen sensors are set to -inf so they can't be selected 
        i = int(np.argmax(values))
        if values[i] <= 1e-14:
            raise RuntimeError("No remaining sensor sees this function")
        return i

    def _solve_infsup(self, Q, chosen):
        A = Q.T @ (self.M @ Q)                # (q_i, q_j)_U
        B = self.sensors[chosen] @ self.Z.T   # (q_i, z_n)_U
        S = B.T @ scipy.linalg.solve(A, B, assume_a="pos")
        S = (S + S.T) / 2

        val, vec = scipy.linalg.eigh(S, self.G, subset_by_index=[0, 0])
        z = vec[:, 0]
        beta = np.sqrt(max(val[0], 0.0))

        # part of the worst w that the current sensors miss
        w = self.Z.T @ z
        v = Q @ scipy.linalg.solve(A, B @ z, assume_a="pos")
        return beta, w - v

    def reconstruct(self, y, Q, chosen):
        """y[m] = measurement of sensor chosen[m]."""
        A = Q.T @ (self.M @ Q)
        B = self.sensors[chosen] @ self.Z.T
        m, N = B.shape

        K = np.block([[A, B], [B.T, np.zeros((N, N))]])
        rhs = np.concatenate([y, np.zeros(N)])
        sol = scipy.linalg.solve(K, rhs, assume_a="sym")

        eta, z = sol[:m], sol[m:]
        return self.Z.T @ z + Q @ eta