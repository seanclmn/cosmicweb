"""3D Zel'dovich cosmic web, rendered as an interactive plotly scene."""

import numpy as np

from cosmicweb.zeldovich import particle_density, run

N, L = 500, 400.0  # grid cells per side, box size (Mpc/h)
D = 2  # output time


def main() -> None:
    from cosmicweb.plot import plot_particles_3d

    (x, y, z), _ = run(N, L, D, ndim=3)
    rho = particle_density(
        (x, y, z), L, M=N // 2
    )  # coarser grid, ~8 particles per cell
    plot_particles_3d(x, y, z, L, color_by=np.log10(rho))


if __name__ == "__main__":
    main()
