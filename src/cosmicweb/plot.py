import matplotlib.pyplot as plt
import numpy as np


def plot_field(delta, L, out="delta_lin.png", show=True):
    """Plot a slice of the density field and its one-point distribution vs. a Gaussian."""
    N = delta.shape[0]
    sigma = delta.std()

    fig, (ax_slice, ax_hist) = plt.subplots(1, 2, figsize=(12, 5))

    # 2D slice through the middle of the box
    im = ax_slice.imshow(
        delta[:, :, N // 2].T,
        origin="lower",
        extent=(0, L, 0, L),
        cmap="RdBu_r",
        vmin=-3 * sigma,
        vmax=3 * sigma,
    )
    fig.colorbar(im, ax=ax_slice, label=r"$\delta_{\rm lin}$")
    ax_slice.set(
        xlabel="x [Mpc/h]", ylabel="y [Mpc/h]", title=f"Slice z = {L/2:.0f} Mpc/h"
    )

    # histogram of all cells vs. the expected Gaussian PDF
    ax_hist.hist(delta.ravel(), bins=200, density=True, alpha=0.6, label="field")
    x = np.linspace(-5 * sigma, 5 * sigma, 400)
    pdf = np.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    ax_hist.plot(x, pdf, "k-", lw=1.5, label=rf"Gaussian, $\sigma$={sigma:.2f}")
    ax_hist.set(
        xlabel=r"$\delta_{\rm lin}$", ylabel="PDF", title="One-point distribution"
    )
    ax_hist.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    if show:
        plt.show()
    return fig


"#D3AD73" "#D3A673" "#D3A673DC" "#D3CB73DC" "#FFF370DC"

SPACE_COLORS = [
    [0.0, "#2a0f4d"],  # faint violet
    [0.7, "#4b3fb8"],  # deep blue
    [0.8, "#fbb5de"],  # pale blue
    [0.9, "#ff6b9f"],  # warm gold for the densest knots
    [1.0, "#fff6e0"],  # starlight white
]


def plot_field_3d(
    delta, L, out="delta_lin_3d.html", step=2, nsigma=2.0, seed=0, show=True
):
    """Interactive 3D "cosmic web" view of the density field (opens in the browser).

    Each dot is a grid cell with delta > nsigma*sigma, jittered within its cell
    so the grid lattice doesn't show. Denser cells are larger and brighter;
    underdense regions are left empty, like voids. `step` downsamples the grid
    (128^3 -> 64^3 at step=2) so the browser stays responsive.
    """
    import plotly.graph_objects as go

    d = delta[::step, ::step, ::step].astype(np.float32)
    n = d.shape[0]
    cell = L / n
    sigma = float(d.std())
    idx = np.argwhere(d > nsigma * sigma)
    vals = d[tuple(idx.T)]
    rng = np.random.default_rng(seed)
    pos = (idx + rng.random(idx.shape)) * cell

    t = (
        np.clip((vals - nsigma * sigma) / (2 * sigma), 0, 1) ** 0.6
    )  # 0 = faint, 1 = densest
    no_axis = dict(visible=False, showbackground=False)

    fig = go.Figure(
        go.Scatter3d(
            x=pos[:, 0],
            y=pos[:, 1],
            z=pos[:, 2],
            mode="markers",
            marker=dict(
                size=1 + 2.5 * t,
                color=t,
                colorscale=SPACE_COLORS,
                cmin=0,
                cmax=1,
                opacity=0.75,
                line=dict(width=0),
            ),
            customdata=vals,
            hovertemplate="δ = %{customdata:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Cosmic web: δ_lin > {nsigma}σ  ({len(vals):,} cells)",
            font=dict(color="#c9c9e0"),
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        scene=dict(
            xaxis=no_axis,
            yaxis=no_axis,
            zaxis=no_axis,
            bgcolor="black",
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    fig.write_html(out)
    if show:
        fig.show()
    return fig


def plot_particles_3d(
    x,
    y,
    z,
    L,
    color_by=None,
    n_show=150_000,
    out="particles_3d.html",
    seed=0,
    show=True,
):
    """Interactive 3D view of particle positions on a dark, space-like background.

    x, y, z: particle positions (any shape, flattened). A random subset of
    `n_show` particles is drawn so the browser stays responsive.
    color_by: optional per-particle value (same shape as x), e.g. delta_lin at
    each particle's starting cell; higher values are brighter.
    """
    import plotly.graph_objects as go

    x, y, z = (np.asarray(a).ravel() for a in (x, y, z))
    rng = np.random.default_rng(seed)
    pick = rng.choice(x.size, size=min(n_show, x.size), replace=False)

    if color_by is not None:
        c = np.asarray(color_by).ravel()[pick]
        s = c.std()
        t = np.clip((c + s) / (3 * s), 0, 1) ** 0.8  # -1σ..+2σ -> 0..1
    else:
        t = np.full(pick.size, 0.6)

    no_axis = dict(visible=False, showbackground=False, range=[0, L])
    fig = go.Figure(
        go.Scatter3d(
            x=x[pick],
            y=y[pick],
            z=z[pick],
            mode="markers",
            marker=dict(
                size=0.8 + 1.7 * t,
                color=t,
                colorscale=SPACE_COLORS,
                cmin=0,
                cmax=1,
                opacity=0.7,
                line=dict(width=0),
            ),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Zel'dovich particles ({pick.size:,} of {x.size:,} shown)",
            font=dict(color="#c9c9e0"),
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        scene=dict(
            xaxis=no_axis,
            yaxis=no_axis,
            zaxis=no_axis,
            bgcolor="black",
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    fig.write_html(out)
    if show:
        fig.show()
    return fig
