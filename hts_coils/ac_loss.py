"""hysteresis ac loss: analytic critical-state formulas and a numerical
1d H-formulation used to check them.

analytic (per cycle, per unit length of conductor, J/m):
- norris (1970) transport loss, thin strip and elliptical cross-section,
  i = I_peak / Ic.
- halse (1970); brandt & indenbom (1993) magnetization loss of a thin strip of width 2a in a
  perpendicular ac field of amplitude B_m.
- bean slab (per unit volume, J/m^3), the classic reference case.

numerical: an infinite slab in a parallel ac field, H-formulation with a power
law E = Ec (|J|/Jc)^n. this is the same field formulation commonly used for HTS
ac loss in commercial FEM tools, reduced to 1d so it can be checked against the
bean result exactly.
"""
import numpy as np
from scipy.linalg import solve_banded

MU0 = 4e-7 * np.pi


def norris_strip(ic, i):
    """transport loss per cycle per length, thin strip (J/m)."""
    i = np.asarray(i, dtype=float)
    return MU0 * ic ** 2 / np.pi * ((1 - i) * np.log1p(-i) + (1 + i) * np.log1p(i) - i ** 2)


def norris_ellipse(ic, i):
    """transport loss per cycle per length, elliptical cross-section (J/m)."""
    i = np.asarray(i, dtype=float)
    return MU0 * ic ** 2 / np.pi * ((1 - i) * np.log1p(-i) + (2 - i) * i / 2)


def strip_magnetization_loss(ic, half_width, b_m):
    """thin strip (width 2a) in a perpendicular field of amplitude b_m (J/m per cycle).

    halse / brandt-indenbom: Q = 4 mu0 a^2 Jc d H_m [ (2/x) ln cosh x - tanh x ],
    x = H_m / H_d, H_d = Jc d / pi, with Jc d = Ic / (2a) the critical sheet current.
    """
    a = half_width
    jcd = ic / (2 * a)
    h_m = np.asarray(b_m, dtype=float) / MU0
    x = h_m / (jcd / np.pi)
    # ln cosh x written to stay finite at large x
    lncosh = np.abs(x) + np.log1p(np.exp(-2 * np.abs(x))) - np.log(2)
    return 4 * MU0 * a ** 2 * jcd * h_m * (2 / x * lncosh - np.tanh(x))


def bean_slab_loss(jc, half_thickness, h_m):
    """bean slab, loss per cycle per unit volume (J/m^3), field parallel to the faces."""
    h_p = jc * half_thickness
    h_m = np.asarray(h_m, dtype=float)
    return np.where(h_m <= h_p, 2 * MU0 * h_m ** 3 / (3 * h_p),
                    2 * MU0 * h_p * h_m * (1 - 2 * h_p / (3 * h_m)))


def slab_power_law(jc, half_thickness, h_m, freq, n=25, ec=1e-4, nx=100, cycles=2,
                   steps_per_cycle=2000):
    """numerical loss per cycle per unit volume (J/m^3) for the bean slab geometry.

    mu0 dH/dt = -dE/dx and J = -dH/dx (faraday and ampere for B along z, J along y),
    with H(+-a, t) = H_m sin(2 pi f t) and E = Ec sign(J) (|J|/Jc)^n. by symmetry
    only 0 <= x <= a is solved, with E = 0 on the mid-plane. finite volumes in x,
    backward euler in time with a damped newton solve per step (tridiagonal
    jacobian), which stays stable for the steep power laws (n of 100 and more)
    that approach the bean limit. the loss is the area of the last cycle's
    magnetization loop, mu0 * loop integral of H_a d<H>.
    """
    a = half_thickness
    dx = a / nx
    omega = 2 * np.pi * freq
    vol = np.full(nx, dx)
    vol[0] = dx / 2  # node 0 sits on the symmetry plane
    dt = 1 / (freq * steps_per_cycle)

    def e_and_slope(j):
        u = np.minimum(np.abs(j) / jc, 3.0)  # cap keeps newton overshoots finite
        e = ec * np.sign(j) * u ** n
        de = n * ec / jc * u ** (n - 1)
        return e, de

    def residual(h, h_old, hb):
        full = np.append(h, hb)
        j = -(full[1:] - full[:-1]) / dx
        e, de = e_and_slope(j)
        e_left = np.concatenate([[0.0], e[:-1]])
        r = MU0 * vol * (h - h_old) / dt + e - e_left
        # jacobian bands
        diag = MU0 * vol / dt + de / dx + np.concatenate([[0.0], de[:-1]]) / dx
        upper = -de[:-1] / dx
        lower = -de[:-1] / dx
        return r, diag, upper, lower

    h = np.zeros(nx)
    n_steps = cycles * steps_per_cycle
    h_avg, h_app = [], []
    for k in range(1, n_steps + 1):
        hb = h_m * np.sin(omega * k * dt)
        h_old = h.copy()
        for _ in range(200):
            r, d, up, lo = residual(h, h_old, hb)
            ab = np.zeros((3, nx))
            ab[0, 1:] = up
            ab[1] = d
            ab[2, :-1] = lo
            step = solve_banded((1, 1), ab, -r)
            norm0 = np.linalg.norm(r)
            lam = 1.0
            while lam > 1e-4:
                trial = h + lam * step
                if np.linalg.norm(residual(trial, h_old, hb)[0]) < norm0 or lam < 2e-4:
                    break
                lam /= 2
            h = trial
            if np.max(np.abs(lam * step)) < 1e-9 * max(h_m, 1.0):
                break
        else:
            if np.max(np.abs(lam * step)) > 1e-6 * max(h_m, 1.0):
                raise RuntimeError(f"newton did not converge at step {k}; use more steps_per_cycle")
        if k > (cycles - 1) * steps_per_cycle - 1:
            full = np.append(h, hb)
            h_avg.append((np.sum(full) - 0.5 * full[0] - 0.5 * full[-1]) * dx / a)
            h_app.append(hb)
    return float(MU0 * np.trapezoid(h_app, h_avg))
