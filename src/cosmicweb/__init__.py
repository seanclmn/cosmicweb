import numpy as np

N, L = 500, 400.0  # grid cells per side, box size (Mpc/h)
D = 4  # growth factor at your output time
dx = L / N


def P(k, n=-2, kc=0.1):
    """Placeholder power spectrum: power law with a Gaussian cutoff. P(0) = 0."""
    with np.errstate(divide="ignore"):
        p = np.where(k > 0, k**n * np.exp(-((k / kc) ** 2)), 0.0)
    return p


# rfftn keeps only kz >= 0, so the last axis uses rfftfreq
k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
kz1 = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
kx, ky, kz = np.meshgrid(k, k, kz1, indexing="ij")
k2 = kx**2 + ky**2 + kz**2
k2[0, 0, 0] = 1.0  # avoid 0/0 at k=0 (delta_k there is 0 anyway)
kmag = np.sqrt(kx**2 + ky**2 + kz**2)

# gaussian dist
rng = np.random.default_rng(2)
delta_k = np.fft.rfftn(rng.normal(size=(N, N, N))) * np.sqrt(P(kmag))

delta_k[0, 0, 0] = 0.0
delta_lin = np.fft.irfftn(delta_k, s=(N, N, N), axes=(0, 1, 2))
norm = 0.6 / delta_lin.std()  # rms linear delta = 0.6 at D = 1
delta_k *= norm
delta_lin *= norm

psi_x_k = 1j * kx / k2 * delta_k
psi_y_k = 1j * ky / k2 * delta_k
psi_z_k = 1j * kz / k2 * delta_k

psi_x = np.fft.irfftn(psi_x_k, s=(N, N, N), axes=(0, 1, 2))
psi_y = np.fft.irfftn(psi_y_k, s=(N, N, N), axes=(0, 1, 2))
psi_z = np.fft.irfftn(psi_z_k, s=(N, N, N), axes=(0, 1, 2))

# unperturbed (Lagrangian) particle positions: one particle per grid cell
q = np.arange(N) * dx
qx, qy, qz = np.meshgrid(q, q, q, indexing="ij")

x = (qx + D * psi_x) % L  # % L wraps around the periodic box
y = (qy + D * psi_y) % L
z = (qz + D * psi_z) % L


def particle_density(x, y, z, L, M):
    idx = (np.stack([x, y, z]).reshape(3, -1) // (L / M)).astype(int) % M
    counts = np.zeros((M, M, M))
    np.add.at(counts, tuple(idx), 1)
    return (counts[tuple(idx)] / counts.mean()).reshape(x.shape)


def main() -> None:
    from cosmicweb.plot import plot_particles_3d

    rho = particle_density(x, y, z, L, M=N // 2)  # coarser grid, ~8 particles per cell
    plot_particles_3d(x, y, z, L, color_by=np.log10(rho))


if __name__ == "__main__":
    main()
