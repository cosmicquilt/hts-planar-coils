"""semi-analytic field of a circular winding pack (uniform J, rectangular
cross-section), valid everywhere including on and inside the conductor.

a thin cylindrical current sheet has a closed-form off-axis field in terms of
bulirsch's generalized complete elliptic integral cel (derby & olbert,
am. j. phys. 78, 229 (2010)). the thick winding pack is the integral of such
sheets over the radial build, done here by adaptive quadrature. this is used
for each coil's self-field, where a filament grid converges slowly.
"""
import numpy as np
from scipy.integrate import quad

MU0 = 4e-7 * np.pi


def cel(kc, p, c, s, iters=40):
    """bulirsch's complete elliptic integral (vectorized, p > 0)."""
    kc, p, c, s = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (kc, p, c, s)))
    k = np.abs(kc)
    pp = np.sqrt(p)
    cc = c.copy()
    ss = s / pp
    em = np.ones_like(k)
    f = cc
    cc = cc + ss / pp
    g = k / pp
    ss = 2 * (ss + f * g)
    pp = g + pp
    g = em
    em = k + em
    kk = k
    for _ in range(iters):
        done = np.abs(g - k) <= g * 1e-14
        if np.all(done):
            break
        k = 2 * np.sqrt(kk)
        kk = k * em
        f = cc
        cc = cc + ss / pp
        g = kk / pp
        ss = 2 * (ss + f * g)
        pp = g + pp
        g = em
        em = k + em
    return (np.pi / 2) * (ss + cc * em) / (em * (em + pp))


def sheet_field(a, half_length, surface_current, rho, z):
    """(B_rho, B_z) of a thin cylindrical sheet of radius a, |z| < half_length,
    carrying azimuthal surface current density K (A/m)."""
    rho = np.asarray(rho, dtype=float)
    z = np.asarray(z, dtype=float)
    b0 = MU0 * surface_current / np.pi
    zp, zm = z + half_length, z - half_length
    dp = np.sqrt(zp ** 2 + (rho + a) ** 2)
    dm = np.sqrt(zm ** 2 + (rho + a) ** 2)
    alpha_p, alpha_m = a / dp, a / dm
    beta_p, beta_m = zp / dp, zm / dm
    gamma = (a - rho) / (a + rho)
    kp = np.sqrt(np.maximum(zp ** 2 + (a - rho) ** 2, 1e-300) / (zp ** 2 + (a + rho) ** 2))
    km = np.sqrt(np.maximum(zm ** 2 + (a - rho) ** 2, 1e-300) / (zm ** 2 + (a + rho) ** 2))
    g2 = np.maximum(gamma ** 2, 1e-300)
    b_rho = b0 * (alpha_p * cel(kp, 1, 1, -1) - alpha_m * cel(km, 1, 1, -1))
    b_z = b0 * a / (a + rho) * (beta_p * cel(kp, g2, 1, gamma) - beta_m * cel(km, g2, 1, gamma))
    return b_rho, b_z


def pack_field(a1, a2, height, current_density, rho, z):
    """(B_rho, B_z) of a uniform-J winding pack a1 < r < a2, |z| < height/2,
    at arbitrary points (rho, z), by quadrature of sheet_field over the build."""
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    out_r = np.empty(rho.shape)
    out_z = np.empty(rho.shape)
    for idx, (r0, z0) in enumerate(zip(rho.ravel(), z.ravel())):
        brk = [r0] if a1 < r0 < a2 else None

        def fr(a):
            return sheet_field(a, height / 2, current_density, r0, z0)[0]

        def fz(a):
            return sheet_field(a, height / 2, current_density, r0, z0)[1]

        out_r.flat[idx] = quad(fr, a1, a2, points=brk, limit=200, epsabs=0, epsrel=1e-10)[0]
        out_z.flat[idx] = quad(fz, a1, a2, points=brk, limit=200, epsabs=0, epsrel=1e-10)[0]
    return out_r, out_z
