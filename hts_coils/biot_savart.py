"""filamentary biot-savart for coils built from straight segments.

every coil is a set of closed polylines (filaments), each carrying a current.
the field of one straight segment is evaluated in closed form, so the only
discretization error comes from approximating curved paths by polygons and a
finite winding pack by a grid of filaments. both are measured in tests/.
"""
import numpy as np

MU0 = 4e-7 * np.pi


def segments_from_polyline(path, closed=True):
    """(n, 3) points -> start and end arrays of the segments joining them."""
    path = np.asarray(path, dtype=float)
    if closed:
        return path, np.roll(path, -1, axis=0)
    return path[:-1], path[1:]


def field_from_segments(points, starts, ends, currents, chunk=2048):
    """magnetic field (tesla) at `points` (m, 3) from straight segments.

    uses the closed form for a finite straight wire,
        B = mu0 I / 4pi * (r1 x r2) (|r1| + |r2|) / (|r1||r2| (|r1||r2| + r1.r2)),
    with r1, r2 the vectors from the segment's two ends to the field point.
    `currents` is a scalar or one value per segment (amperes).
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    currents = np.broadcast_to(np.asarray(currents, dtype=float), (len(starts),))
    out = np.zeros_like(points)
    for i in range(0, len(points), chunk):
        p = points[i:i + chunk, None, :]
        r1 = p - starts[None]
        r2 = p - ends[None]
        n1 = np.linalg.norm(r1, axis=-1)
        n2 = np.linalg.norm(r2, axis=-1)
        cross = np.cross(r1, r2)
        denom = n1 * n2 * (n1 * n2 + np.einsum("ijk,ijk->ij", r1, r2))
        # points on a segment's own line give 0/0; their field from that
        # segment is zero (or singular on the wire itself), so drop the term
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = np.where(denom > 1e-30, currents[None] * (n1 + n2) / denom, 0.0)
        out[i:i + chunk] = MU0 / (4 * np.pi) * np.einsum("ij,ijk->ik", factor, cross)
    return out


class Coil:
    """a coil = filaments (closed polylines) that share one terminal current.

    `filaments` is a list of (n, 3) arrays. `turns_per_filament` spreads the
    coil's ampere-turns over the filaments: a winding pack of N turns modeled
    with M filaments gives each filament N/M of the current-times-turns.
    """

    def __init__(self, filaments, n_turns, name=""):
        self.filaments = [np.asarray(f, dtype=float) for f in filaments]
        self.n_turns = n_turns
        self.name = name
        starts, ends = zip(*(segments_from_polyline(f) for f in self.filaments))
        self.starts = np.concatenate(starts)
        self.ends = np.concatenate(ends)
        self.weight = n_turns / len(self.filaments)

    def field(self, points, current):
        """field at `points` when the terminal current is `current` (A)."""
        return field_from_segments(points, self.starts, self.ends, current * self.weight)

    def field_per_amp(self, points):
        return self.field(points, 1.0)


def total_field(coils, currents, points):
    b = np.zeros((len(np.atleast_2d(points)), 3))
    for coil, current in zip(coils, currents):
        if current != 0:
            b += coil.field(points, current)
    return b
