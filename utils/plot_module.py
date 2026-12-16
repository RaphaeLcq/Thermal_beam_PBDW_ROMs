    import numpy as np
    import matplotlib.pyplot as plt


    def heat_map(x, t, u, title = "Space-time heatmap of u", cmap = "turbo"):
        """ Plot a 2D heatmap of the spacetime u function

        Args:
            x (np.ndarray(N+1,float)) : Spatial mesh
            t (np.ndarray(n_steps +1, float)): Time discretization
            u (np.ndarray(n_steps+1, N+1), float): u[i](np.ndarray(N+1,float) is the spatial function u at time t = dt * i

        Returns:
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        # u has shape (time, space): time on the vertical axis, space on the horizontal axis
        mesh = ax.pcolormesh(x, t, u, shading="auto", cmap=cmap)
        fig.colorbar(mesh, ax=ax, label="u(x, t)")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        ax.set_title(title)
        plt.tight_layout()
        plt.show()
        plt.close(fig)
        return fig


    def probe_time(x_i, t, u):
        """    # Plot the value of u(t) at x_i for all t

        Args:
            x_i (int): Number of the spatial DOF we are looking at 
            t (np.ndarray(n_steps +1, float)): Time discretization
            u (np.ndarray(n_steps+1, N+1), float): u[i](np.ndarray(N+1,float) is the spatial function u at time t = dt * i

        Returns:
        """
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t, u[:, x_i])
        ax.set_xlabel("t")
        ax.set_ylabel(f"u(t) at x_{x_i}")
        ax.set_title(f"Time evolution of u at spatial DOF {x_i}")
        ax.grid(True)
        plt.tight_layout()
        plt.show()
        plt.close(fig)
        return fig


    def plot_space_variations(t_i, x, u):
        """ Plot the value of u at t_i for all x

        Args:
            x (np.ndarray(N+1,float)) : Spatial mesh
            t_i (int): Number of the time discretization
            u (np.ndarray(n_steps+1, N+1), float): u[i](np.ndarray(N+1,float) is the spatial function u at time t = dt * i
        """
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, u[t_i, :])
        ax.set_xlabel("x")
        ax.set_ylabel(f"u(x) at step {t_i}")
        ax.set_title(f"Spatial profile of u at time step {t_i}")
        ax.grid(True)
        plt.tight_layout()
        plt.show()
        plt.close(fig)
        return fig