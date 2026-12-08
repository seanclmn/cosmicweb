"""Export 2D particle positions as HP-GL, one pen dot per particle."""

import numpy as np

UNITS_PER_MM = 40  # HP-GL plotter unit = 0.025 mm


def _serpentine(px, py):
    """Order points in back-and-forth horizontal strips to keep pen travel short."""
    n_strips = max(1, int(np.sqrt(px.size / 2)))
    strip = (py - py.min()) * n_strips // (np.ptp(py) + 1)
    along = np.where(strip % 2 == 0, px, -px)  # reverse direction on odd strips
    return np.lexsort((along, strip))


def write_hpgl(
    x,
    y,
    L,
    out="particles_2d.hpgl",
    n_points=20_000,
    size_mm=175.0,
    origin_mm=(10.0, 10.0),
    pen=1,
    seed=0,
):
    """Write particle positions to an HP-GL file as pen dots; returns the dot count.

    x, y: particle positions in [0, L) (any shape, flattened).
    n_points: random subset to plot (None = all). Every particle is far too many
    for a pen plotter; a random subset keeps the density contrast of the web.
    size_mm: side of the square plot area. origin_mm: its lower-left corner,
    measured from the plotter origin.

    Particles landing on the same plotter unit are merged into one dot, so the
    count returned can be a little below n_points.
    """
    x, y = (np.asarray(a).ravel() for a in (x, y))
    if n_points is not None and n_points < x.size:
        pick = np.random.default_rng(seed).choice(x.size, size=n_points, replace=False)
        x, y = x[pick], y[pick]

    size = int(round(size_mm * UNITS_PER_MM))
    ox, oy = (int(round(o * UNITS_PER_MM)) for o in origin_mm)
    px = np.clip((x / L * size).astype(int), 0, size - 1) + ox
    py = np.clip((y / L * size).astype(int), 0, size - 1) + oy

    pts = np.unique(np.stack([px, py], axis=1), axis=0)
    pts = pts[_serpentine(pts[:, 0], pts[:, 1])]

    with open(out, "w") as f:
        f.write(f"IN;SP{pen};\n")
        # pen up, move, pen down in place = one dot
        f.writelines(f"PU{a},{b};PD{a},{b};\n" for a, b in pts.tolist())
        f.write("PU0,0;SP0;\n")
    return len(pts)


def main() -> None:
    from cosmicweb.sim2d import D, L, N
    from cosmicweb.zeldovich import run

    (x, y), _ = run(N, L, D, ndim=2)
    out = "particles_2d.hpgl"
    n = write_hpgl(x, y, L, out=out)
    print(f"wrote {n:,} dots to {out}")


if __name__ == "__main__":
    main()
