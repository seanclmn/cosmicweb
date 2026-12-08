"""Shared, dimension-agnostic pieces of the Zel'dovich simulation.

Everything here works for any number of dimensions (`ndim`), so the 2D and 3D
scripts only differ in their parameters and plotting.
"""

import numpy as np

# growth factor at your output time
# D(t): linear growth factor
# a universal, time-dependent function to describe how much
# small density fluctuations in the universe grow over cosmic
# time due to gravity

# ΛCDM integral to model D(a), as a function of scale factor a(z) = 1/(1+z)
# integrate using the heath/carrol integral:

# from scipy.integrate import quad

# def growth_factor(z, )


# P(k) is the matter power spectrum - a statistical function in cosmology to
# measure how clumpy the universe is across different physical length scales


# Good to think of as the recipe for generating realistic initial conditions
# for our model universe, instead of using arbitrary sine waves.
def P(k, n=-2, kc=0.1):
    """Placeholder power spectrum: power law with a Gaussian cutoff. P(0) = 0."""
    with np.errstate(divide="ignore"):
        p = np.where(k > 0, k**n * np.exp(-((k / kc) ** 2)), 0.0)
    return p


def wavevectors(N, L, ndim):
    """Wavevector components on the rfftn grid (last axis keeps only k >= 0)."""
    dx = L / N
    k = 2 * np.pi * np.fft.fftfreq(N, d=dx)
    k_last = 2 * np.pi * np.fft.rfftfreq(N, d=dx)
    return np.meshgrid(*([k] * (ndim - 1) + [k_last]), indexing="ij")


def linear_density_field(N, L, ndim, seed=2, rms=0.6, power=P):
    """Gaussian random field with power spectrum `power`, normalised to `rms` at D = 1.

    Returns (delta_k, delta_lin, kvec).
    """
    shape = (N,) * ndim
    kvec = wavevectors(N, L, ndim)
    kmag = np.sqrt(sum(ki**2 for ki in kvec))

    rng = np.random.default_rng(seed)
    delta_k = np.fft.rfftn(rng.normal(size=shape)) * np.sqrt(power(kmag))
    delta_k[(0,) * ndim] = 0.0

    delta_lin = np.fft.irfftn(delta_k, s=shape)
    norm = rms / delta_lin.std()
    return delta_k * norm, delta_lin * norm, kvec


# Lagrangian displacement field psi to first order
def displacement_field(delta_k, kvec, N):
    """Zel'dovich displacement psi = -grad(phi), with div(psi) = -delta."""
    ndim = len(kvec)
    k2 = sum(ki**2 for ki in kvec)
    k2[(0,) * ndim] = 1.0  # avoid 0/0 at k=0 (delta_k there is 0 anyway)
    return [np.fft.irfftn(1j * ki / k2 * delta_k, s=(N,) * ndim) for ki in kvec]


def zeldovich_positions(psi, L, D):
    """Move one particle per grid cell from its Lagrangian position by D * psi."""
    N = psi[0].shape[0]
    q = np.arange(N) * (L / N)
    grid = np.meshgrid(*([q] * len(psi)), indexing="ij")
    return [(qi + D * pi) % L for qi, pi in zip(grid, psi)]  # % L: periodic box


def particle_density(positions, L, M):
    """Density contrast (rho / mean rho) at each particle, via counts on an M^ndim grid."""
    ndim = len(positions)
    shape = positions[0].shape
    idx = (np.stack(positions).reshape(ndim, -1) // (L / M)).astype(int) % M
    counts = np.zeros((M,) * ndim)
    np.add.at(counts, tuple(idx), 1)
    return (counts[tuple(idx)] / counts.mean()).reshape(shape)


def run(N, L, D, ndim, seed=2):
    """Full pipeline: returns (positions, delta_lin)."""
    delta_k, delta_lin, kvec = linear_density_field(N, L, ndim, seed=seed)
    psi = displacement_field(delta_k, kvec, N)
    return zeldovich_positions(psi, L, D), delta_lin


def zeldovich_density(delta_k, kvec, N, D):
    """Analytic Zel'dovich density rho/rho_bar = 1 / |det(I + D * dpsi/dq)| per particle.

    Smooth and free of particle-counting noise; reduces to 1 + D * delta_lin
    at early times. Diverges (caustics) where streams cross, so clip before use.
    """
    ndim = len(kvec)
    shape = (N,) * ndim
    k2 = sum(ki**2 for ki in kvec)
    k2[(0,) * ndim] = 1.0
    jac = np.empty(shape + (ndim, ndim))
    for i in range(ndim):
        for j in range(i, ndim):
            # d psi_i / d q_j = IFFT(-k_i k_j / k^2 * delta_k)
            jac[..., i, j] = jac[..., j, i] = np.fft.irfftn(
                -kvec[i] * kvec[j] / k2 * delta_k, s=shape
            )
    jac *= D
    jac += np.eye(ndim)
    return 1.0 / np.maximum(np.abs(np.linalg.det(jac)), 1e-6)
