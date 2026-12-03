"""closed-form magnetostatic references used to validate the numerical models."""
import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4e-7 * np.pi


def loop_field(a, current, r, z):
    """(B_r, B_z) of a circular filament of radius a in the plane z = 0.

    standard elliptic-integral result (e.g. smythe, static and dynamic
    electricity, sec. 7.10), with m = k^2 = 4 a r / ((a + r)^2 + z^2).
    """
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    q = (a + r) ** 2 + z ** 2
    m = 4 * a * r / q
    k_, e_ = ellipk(m), ellipe(m)
    d = (a - r) ** 2 + z ** 2
    c = MU0 * current / (2 * np.pi * np.sqrt(q))
    bz = c * (k_ + (a ** 2 - r ** 2 - z ** 2) / d * e_)
    with np.errstate(divide="ignore", invalid="ignore"):
        br = np.where(r > 1e-12, c * z / r * (-k_ + (a ** 2 + r ** 2 + z ** 2) / d * e_), 0.0)
    return br, bz


def loop_flux(a, current, r, z):
    """poloidal flux function psi = r A_phi of a circular filament (T m^2 / rad)."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    m = 4 * a * r / ((a + r) ** 2 + z ** 2)
    k = np.sqrt(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        a_phi = np.where(
            m > 1e-14,
            MU0 * current / (np.pi * k) * np.sqrt(a / np.maximum(r, 1e-300))
            * ((1 - m / 2) * ellipk(m) - ellipe(m)),
            0.0,
        )
    return r * a_phi


def loop_on_axis(a, current, z):
    return MU0 * current * a ** 2 / (2 * (a ** 2 + np.asarray(z) ** 2) ** 1.5)


def thin_solenoid_on_axis(a, length, n_turns, current, z):
    """on-axis B_z of a thin solenoid centered at z = 0."""
    n = n_turns / length
    z = np.asarray(z, dtype=float)
    zp, zm = z + length / 2, z - length / 2
    return MU0 * n * current / 2 * (zp / np.hypot(zp, a) - zm / np.hypot(zm, a))


def thick_solenoid_on_axis(a1, a2, height, current_density, z):
    """on-axis B_z of a uniform-J winding pack a1 < r < a2, |z| < height/2.

    integrating the thin-solenoid result over the radial build gives
    B_z = mu0 J / 2 [f(z + b) - f(z - b)],
    f(u) = u ln((a2 + sqrt(a2^2 + u^2)) / (a1 + sqrt(a1^2 + u^2))), b = height / 2.
    at z = 0 this is the familiar mu0 J a1 beta ln((alpha + sqrt(alpha^2 + beta^2)) /
    (1 + sqrt(1 + beta^2))) with alpha = a2/a1, beta = b/a1 (montgomery).
    """
    b = height / 2
    z = np.asarray(z, dtype=float)

    def f(u):
        return u * np.log((a2 + np.sqrt(a2 ** 2 + u ** 2)) / (a1 + np.sqrt(a1 ** 2 + u ** 2)))

    return MU0 * current_density / 2 * (f(z + b) - f(z - b))


def straight_wire(current, distance):
    """field of an infinite straight wire."""
    return MU0 * current / (2 * np.pi * distance)
