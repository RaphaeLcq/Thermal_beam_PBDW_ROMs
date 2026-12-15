%load_ext autoreload
%autoreload 2

import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg

from PBDW.PBDW import ExplicitPBDW
from PGD.PGD import PGD

from config import c, q, L, N, T, n_steps, dt, t
from reference import mesh
from reference import *
from utils import *

# ---------- mesh and PGD ----------
x, h, elements = mesh.build_mesh(L, N)
n_x = len(x)

alpha_min = 1e-3
alpha_max = 1
alphas = parameter_grid.generate_paramer_grid(alpha_min, alpha_max, 100)

beamPGD = PGD(x, h, elements, t, alphas)
conv_tol = 1e-5
max_modes = 10
adi_conv_tol = 1e-4
adi_iter_max = 10

beamPGD.build_PGD(conv_tol, max_modes, adi_conv_tol, adi_iter_max)
beamPGD.orthonormalize()

# ---------- ExplicitPBDW offline ----------

dense = lambda A: A.toarray() if hasattr(A, "toarray") else np.asarray(A)

M, K = assembly.assemble_matrices(elements, h)
F = assembly.assemble_load(N, q, c)

M_full, K_full = dense(M), dense(K)

if M_full.shape[0] != n_x:
    raise ValueError("M and K should include the boundary nodes.")

A_U = K_full + M_full / L**2

# Sensors: Gaussian local averages
centers = x
width = 0.025 * L

sensors = np.array([
    M_full @ np.exp(-0.5 * ((x - xc) / width)**2)
    for xc in centers
])

sensors /= sensors.sum(axis=1, keepdims=True)

# ExplicitPBDW
pbdw = ExplicitPBDW(
    PGD=beamPGD,
    M_sensors=len(sensors),
    sensors=sensors,
    innerProduct=A_U
)

pbdw.build(M_max=20, tol_stab=0.5)

chosen = np.asarray(pbdw.chosen, dtype=int)

# ---------- online ----------
alpha_index = 50
alpha_test = alphas[alpha_index]


uPGD_t = beamPGD.reconstruct_spacetime_trajectory(alpha_index)
u_ref = reference_sol.ref_sol(x, t, q, c, alphas[alpha_index], L, 50)

lbda = 2
space_bias = 1 + 0*np.sin(lbda * 2 * np.pi * x * L) * 0.01
bias = np.array([space_bias for j in range(n_steps + 1)])
u_biased = u_ref + bias
# u_biased = u_ref 
# u_biased = uPGD_t 

xi = 0

def space_first(u):
    return u if u.shape[0] == n_x else u.T

U_ref = space_first(u_biased)

# Noise-free measurements at the selected sensors
Y = sensors[chosen] @ U_ref

u_PBDW = np.zeros_like(U_ref, dtype=float)
eta_t = np.zeros_like(U_ref, dtype=float)
z_t = np.zeros_like(U_ref, dtype=float)

mu_indices = np.zeros(U_ref.shape[1], dtype=int)

for n in range(U_ref.shape[1]):

    z, eta, mu_index = pbdw.reconstruct(n, Y[:, n], xi = xi)

    z_t[:, n] = z
    eta_t[:, n] = eta
    u_PBDW[:, n] = z + eta

    mu_indices[n] = mu_index

z_t = z_t.T
eta_t = eta_t.T
u_PBDW = u_PBDW.T
# ---------- plots ----------

plot_module.heat_map(x=x, t=t, u=u_ref, title="Reference")
plot_module.heat_map(x=x, t=t, u=u_biased, title="Biased reference")
plot_module.heat_map(x=x, t=t, u=z_t, title="PGD background")
plot_module.heat_map(x=x, t=t, u=eta_t, title="ExplicitPBDW correction")
plot_module.heat_map(x=x, t=t, u=bias, title="True bias")
plot_module.heat_map(x=x, t=t, u=u_PBDW, title="ExplicitPBDW reconstruction")


plt.figure()
plt.plot(t, alphas[mu_indices], "o", label = 'Identified parameter')
plt.plot(t, alphas[alpha_index]*np.ones(len(t)), linestyle = 'dashed', label = 'Reference alpha')
plt.ylabel(r'$\alpha$')
plt.xlabel('Time t')
plt.ylim((alpha_min, alpha_max))
plt.xlim((0,1))
plt.title('Parameter identification')
plt.legend()
plt.show()
plt.close()


# Selected sensor locations
plt.figure()
plt.plot(np.arange(1, len(chosen) + 1), centers[chosen], "o")
plt.ylabel(r"$x$ [m]")
plt.xlabel("Selection order")
plt.title("Selected sensors")
plt.ylim((0, L))
plt.show()
plt.close()

# Gaussian sensitivity of the 8th selected sensor
sensor_index = min(7, len(chosen) - 1)

gaussian_sensor_view = (
    1 / np.sqrt(2 * np.pi * width**2)
    * np.exp(
        -(x - centers[chosen[sensor_index]])**2 / (2 * width**2)
    )
)

plt.plot(x, np.zeros(len(x)))
plt.scatter(centers[chosen], np.zeros(len(chosen)),
            marker="o", color="red")
plt.plot(
    x, gaussian_sensor_view,
    linestyle="dashed", color="green",
    label=f"Gaussian sensitivity of selected sensor {sensor_index + 1}"
)
plt.plot(
    [centers[chosen[sensor_index]]] * 2,
    [0, np.max(gaussian_sensor_view)]
)
plt.legend()
plt.xlabel("x [m]")
plt.title("Position in the beam of the sensors")
plt.show()
plt.close()

timeWeights = numerical_integration.build_integration_weights(t)
for name, u in [("PGD", uPGD_t), ("PBDW", u_PBDW)]:
    global_err = errors.spatiotemporal_L2_err(u, u_biased, M, timeWeights, relative=True)
    node_err = errors.grid_err(u, u_biased, mass=M, relative=True)
    plot_module.heat_map(
        x, t, node_err, cmap="Reds",
        title=f"Relative error of the {name}, spacetime error = {100*global_err:.3}%")


# PGD approximation error
E = space_first(u_ref) - space_first(uPGD_t)

# Orthogonality of the actual PGD error to the PGD spatial basis
orthogonality_error = pbdw.Z @ pbdw.innerProduct @ E

print(
    "Relative PGD-error orthogonality:",
    np.linalg.norm(orthogonality_error)
    / np.linalg.norm(E)
)

# Dimensions and rank of the current orthogonality constraint
Q = pbdw.Q[:, chosen]
B = Q.T @ pbdw.innerProduct @ pbdw.Z.T

print("Number of PGD modes:", pbdw.Z.shape[0])
print("Number of selected sensors:", len(chosen))
print("Rank of B.T:", np.linalg.matrix_rank(B.T))
print("Dimension of admissible correction space:",
      len(chosen) - np.linalg.matrix_rank(B.T))