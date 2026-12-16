import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import matplotlib.pyplot as plt
import numpy as np

from POD import build_snapshots, POD
from PBDW.PBDW import ImplicitPBDW

from config import c, q, L, N, T, n_steps, dt, t
from reference import mesh
from reference import *
from utils import *

# ---------- snapshots and POD ----------
x, h, elements = mesh.build_mesh(L, N)
n_x = len(x)
alphas = parameter_grid.generate_paramer_grid(8e-2, 1.2e-1, 2)
snapshots = build_snapshots.generate_snapshots(alphas, x, t, q, c)   # (n_x, n_snap)

test_POD = POD.POD()
test_POD.build_POD(snapshots, tol=0)
ratio = test_POD.singular_values / test_POD.singular_values[0]
N_modes = np.where(ratio < 1e-5)[0][0]
test_POD.truncate_basis(N_modes)

M, K = assembly.assemble_matrices(elements, h)
F = assembly.assemble_load(N, q, c)
test_POD.set_reduced_matrices(M, K, F)

# ---------- PBDW offline ----------
dirichlet_dofs = []
free = np.setdiff1d(np.arange(n_x), dirichlet_dofs)

dense = lambda A: A.toarray() if hasattr(A, "toarray") else np.asarray(A)
M_full, K_full = dense(M), dense(K)
if M_full.shape[0] != n_x:
    raise ValueError("M and K should include the boundary nodes")
A_U = K_full + M_full / L**2                  # H^1 norm

Z_N = test_POD.basis[free, :N_modes].T           # background space = POD modes

# sensors: Gaussian local averages
centers = x
width = 0.025 * L
sensors = np.array([M_full @ np.exp(-0.5 * ((x - xc) / width) ** 2) for xc in centers])
sensors /= sensors.sum(axis=1, keepdims=True)

pbdw = ImplicitPBDW(A_U, Z_N, sensors[:, free])
chosen, Q, betas, app_err = pbdw.build(M_max=20, tol_stab=0.5)

# ---------- online ----------
alpha_test = 1.1e-1
u_ref = reference_sol.ref_sol(x, t, q, c, alpha_test, L, 50)  

lbda = 2
space_bias = np.sin(lbda * 2*np.pi*x/L)
time_bias = np.exp(-t/T)
bias = np.array([space_bias*time_bias[j] for j in range(n_steps + 1)])
u_biased = u_ref + bias
uPOD_t = test_POD.approximate_timespace(parameter=alpha_test, n_steps=n_steps, dt=dt)


def space_first(u):
    return u if u.shape[0] == n_x else u.T


U_ref = space_first(u_biased)
Y = sensors[chosen] @ U_ref                      # noise-free measurements
u_PBDW = np.zeros_like(U_ref, dtype=float)
eta_t = np.zeros_like(U_ref, dtype=float)
z_t = np.zeros_like(U_ref, dtype=float)
sin_t = np.zeros_like(U_ref, dtype = float)
for n in range(U_ref.shape[1]):
    z, eta = pbdw.reconstruct(Y[:, n], Q, chosen)
    eta_t[free, n] = eta
    z_t[free, n] = z
    u_PBDW[free, n] = z + eta
u_PBDW = u_PBDW.T
eta_t = eta_t.T
z_t = z_t.T

# ---------- plots ----------
plot_module.heat_map(x=x, t=t, u=u_ref, title="Reference")
plot_module.heat_map(x=x, t=t, u=u_biased, title=r"Biased reference = $u_\text{ref} + \eta = \sin({lbda}$"+r"$\cdot 2\pi\,x/L)e^{-t/T}$")
plot_module.heat_map(x=x, t=t, u=z_t, title=r"POD background $z_{N,M}$")
plot_module.heat_map(x=x, t=t, u=eta_t, title=r"ExplicitPBDW correction $\eta_{N,M}$")
plot_module.heat_map(x=x, t=t, u=bias, title=rf"True bias $\eta = \sin({lbda}$"+r"$\cdot 2\pi\,x/L)e^{-t/T}$")
plot_module.heat_map(x=x, t=t, u=u_PBDW, title=r"PBDW reconstruction $u_{N,M} = z_{N,M} + \eta_{N,M}$ with " + f"M = {pbdw.M_sensors} and N = {N_modes}")

fig, axs = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
axs[0].plot(np.arange(1, len(betas) + 1), betas, marker="o")
axs[0].set(xlabel="M", ylabel=r"$\beta_{N,M}$", title="Stability stage")
axs[1].semilogy(np.arange(len(betas), len(betas) + len(app_err)), app_err, marker="o")
axs[1].set(xlabel="M", ylabel="max relative error", title="Approximation stage")
axs[2].plot(np.arange(1, len(chosen) + 1), centers[chosen], "o")
axs[2].set(ylabel=r"$x$ [m]", xlabel="selection order", title="Sensors", ylim=(0, L))
plt.show()
plt.close()

gaussian_sensor_view = 1/np.sqrt(2*np.pi*L**2) * np.exp( -(x- centers[chosen[7]])**2/(2*width**2) )

plt.plot(x, np.zeros(len(x)))
plt.scatter(centers[chosen], np.zeros(len(chosen)), marker = 'o', color = 'red')
plt.plot(x, gaussian_sensor_view, linestyle = 'dashed', color = 'green', label = 'Gaussian sensitivity of the 8-th sensor')
plt.plot([centers[chosen[7]],centers[chosen[7]]],[0, np.max(gaussian_sensor_view)])
plt.legend()
plt.xlabel('x [m]')
plt.title('Position in the beam of the sensors')
plt.show()
plt.close()

timeWeights = numerical_integration.build_integration_weights(t)
for name, u in [("POD", uPOD_t), ("PBDW", u_PBDW)]:
    global_err = errors.spatiotemporal_L2_err(u, u_biased, M, timeWeights, relative=True)
    node_err = errors.grid_err(u, u_biased, mass=M, relative=True)
    plot_module.heat_map(
        x, t, node_err, cmap="Reds",
        title=f"Relative error of the {name}, spacetime error = {100*global_err:.3}%")