import sys 
import os 

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)

import numpy as np
import matplotlib.pyplot as plt

from PGD import PGD

from utils import *
from config import  c, q, L, N, T, n_steps, dt, t
from reference import mesh

a = 0.8e-1
b = 1.2e-1
N_parameters = 101
dmu = (b - a)/N_parameters

alpha_test =  1.1e-1

alpha_grid = parameter_grid.generate_paramer_grid(a, b, N_parameters)
from reference import mesh 
alpha_index = np.where(np.isclose(alpha_grid, alpha_test, atol = dmu))[0][0]

x, h, elements = mesh.build_mesh(L, N)

beamPGD = PGD.PGD(x, h, elements, t, alpha_grid)

conv_tol = 1e-5
max_modes = 20
adi_conv_tol = 1e-4
adi_iter_max = 10

beamPGD.build_PGD(conv_tol, max_modes, adi_conv_tol, adi_iter_max)

u_traj = beamPGD.reconstruct_spacetime_trajectory(alpha_index)
plot_module.heat_map(x, t, u_traj, title="PGD result")

u_ref = reference_sol.ref_sol(x, t, q, c, alpha_test, L, 50)

plot_module.heat_map(x = x,t = t, u = u_ref)

modes_index = np.arange(0, beamPGD.N_PGD) + 1
plt.plot(modes_index, beamPGD.criteron_history, marker = 'o')
plt.yscale('log')
plt.ylabel(r'Amplitude $\| X_i \odot T_i \odot \lambda_i\| / \| X_1 \odot T_1 \odot \lambda_1\|$')
plt.ylim(1e-3, 1)
plt.xlabel('Mode')
plt.xlim(0, 20)
plt.xticks(np.arange(0, 21, 2))
plt.grid(which='major', linestyle='-')
plt.grid(which='minor', linestyle=':')
plt.show()
plt.close()

fig, axs = plt.subplots(3, 3, figsize=(14, 9), constrained_layout=True)
for i in range(3):
    axs[i,0].plot(x, beamPGD.X_list[i])
    axs[i,0].set_xlabel(r'$x$ [m]')
    axs[i,0].set_ylabel(fr'$X_{1+i}$')
    axs[i,1].plot(t, beamPGD.T_list[i])
    axs[i,1].set_xlabel(r'$t$ [s]')
    axs[i,1].set_ylabel(fr'$T_{1+i}$')
    axs[i,2].plot(alpha_grid, beamPGD.Lbda_list[i])
    axs[i,2].set_xlabel(r'$\alpha$')
    axs[i,2].set_ylabel(fr'$\lambda_{1+i}$')
plt.show()
plt.close()

from utils import errors

global_err = errors.spatiotemporal_L2_err(u_traj, u_ref, beamPGD.M, beamPGD.timeWeights, relative = True)

node_err = errors.grid_err(u_traj, u_ref, mass = beamPGD.M, relative = True)
plot_module.heat_map(x, t, node_err, title=f"Relative error of the PGD, where the relative spacetime error = {100*global_err:.3}%", cmap = "Reds")


beamPGD.orthonormalize()

fig, axs = plt.subplots(3, 3, figsize=(14, 9), constrained_layout=True)
for i in range(3):
    axs[i,0].plot(x, beamPGD.X_list[i])
    axs[i,0].set_xlabel(r'$x$ [m]')
    axs[i,0].set_ylabel(fr'$X_{1+i}$')
    axs[i,1].plot(t, beamPGD.T_list[i])
    axs[i,1].set_xlabel(r'$t$ [s]')
    axs[i,1].set_ylabel(fr'$T_{1+i}$')
    axs[i,2].plot(alpha_grid, beamPGD.Lbda_list[i])
    axs[i,2].set_xlabel(r'$\alpha$')
    axs[i,2].set_ylabel(fr'$\lambda_{1+i}$')
plt.show()
plt.close()
global_err = errors.spatiotemporal_L2_err(u_traj, u_ref, beamPGD.M, beamPGD.timeWeights, relative = True)

node_err = errors.grid_err(u_traj, u_ref, mass = beamPGD.M, relative = True)
plot_module.heat_map(x, t, node_err, title=f"Relative error of the PGD, where the relative spacetime error = {100*global_err:.3}%", cmap = "Reds")
