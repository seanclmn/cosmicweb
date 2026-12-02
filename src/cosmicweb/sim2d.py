"""2D Zel'dovich cosmic web, rendered with matplotlib."""

import numpy as np

from cosmicweb.zeldovich import (
    displacement_field,
    linear_density_field,
    zeldovich_density,
    zeldovich_positions,
)

N, L = 2048, 100000.0  # grid cells per side, box size (Mpc/h); 2D is cheap, so go finer
D = 2  # growth factor at output time (weaker than 3D: less shell crossing)

# fixed colour scale in log10(rho/rho_bar): 0.2x mean -> darkest, 30x mean -> brightest.
# Fixed (not relative) so the early universe, D -> 0, renders as a smooth uniform glow.
LOG_RHO_RANGE = (-0.7, 1.5)


def main(D=D, out="particles_2d.png", show=True) -> None:
    from cosmicweb.plot import plot_particles_2d

    delta_k, _, kvec = linear_density_field(N, L, ndim=2)
    psi = displacement_field(delta_k, kvec, N)
    x, y = zeldovich_positions(psi, L, D)
    rho = zeldovich_density(delta_k, kvec, N, D)
    plot_particles_2d(
        x, y, L, color_by=np.log10(rho), vrange=LOG_RHO_RANGE, out=out, show=show
    )


if __name__ == "__main__":
    main()
