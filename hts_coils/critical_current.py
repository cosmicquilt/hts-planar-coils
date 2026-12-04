"""REBCO critical current Ic(B, T, theta) and operating margins.

field and temperature scaling follow senatore et al., supercond. sci. technol.
29 (2016) 014002, eq. (2):

    Jc(T, B) = Jc0 exp(-T / T*) B^(-alpha),

which holds from ~0.1 T up to ~60% of the irreversibility field for tapes from
six manufacturers; the exponential T law holds to ~50 K for B || c (10-40 K for
B || ab), with alpha ~ 0.55-0.75 (B || c, nearly constant 5-40 K) and
T* ~ 20-30 K at 0.5 T (T* varies with field and angle). their Ic criterion is
0.1 uV/cm. defaults below (alpha = 0.7, T* = 25 K) sit inside
those reported ranges; they are not a fit to any one tape.

anisotropy uses the blatter-geshkenbein-larkin effective field,
B_eff = B sqrt(cos^2 theta + sin^2 theta / gamma^2), theta measured from the
c-axis (the tape normal). real tapes with artificial pinning have peaks this
smooth form does not capture; gamma is an assumption to replace with vendor
angular data.

the absolute scale is set by one reference point, Ic_ref at (B_ref, T_ref,
B || c). Ic_ref is meant at 1 uV/cm, the criterion data_qa.py uses;
senatore et al. quote Ic at 0.1 uV/cm, which reads several percent lower for
n of 20-40. the default is illustrative; a design study should anchor it to the
supplier's certificate or in-house short-sample data (see data_qa.py).
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class RebcoIc:
    ic_ref: float = 700.0  # A, per tape, at (b_ref, t_ref, B || c); illustrative
    b_ref: float = 5.0  # T
    t_ref: float = 20.0  # K
    alpha: float = 0.7
    t_star: float = 25.0  # K
    gamma: float = 3.0  # effective-field anisotropy (fit value); Ic(B||ab)/Ic(B||c) = gamma**alpha ~ 2.2
    b_floor: float = 0.1  # T; below this the power law is held flat (out of fit range)
    tc: float = 92.0  # K; smooth cutoff so Ic -> 0 at Tc: -0.1% at 30 K, -2.6% at 50 K

    def b_eff(self, b, theta):
        b = np.abs(np.asarray(b, dtype=float))
        theta = np.asarray(theta, dtype=float)
        return b * np.sqrt(np.cos(theta) ** 2 + np.sin(theta) ** 2 / self.gamma ** 2)

    def cutoff(self, t):
        t = np.asarray(t, dtype=float)
        return np.clip(1 - (t / self.tc) ** 6, 0.0, 1.0)

    def ic(self, b, t, theta=0.0):
        """critical current (A) of one tape at field magnitude b (T), temperature t (K)."""
        be = np.maximum(self.b_eff(b, theta), self.b_floor)
        t = np.asarray(t, dtype=float)
        return (self.ic_ref * (be / self.b_ref) ** (-self.alpha)
                * np.exp(-(t - self.t_ref) / self.t_star) * self.cutoff(t) / self.cutoff(self.t_ref))

    def ic_vector(self, b_vec, tape_normal, t):
        """Ic from field vectors (k, 3) and the local tape normal / c-axis (k, 3)."""
        bmag = np.linalg.norm(b_vec, axis=1)
        b_perp = np.abs(np.einsum("ij,ij->i", b_vec, tape_normal))
        theta = np.arccos(np.clip(b_perp / np.maximum(bmag, 1e-30), 0, 1))
        return self.ic(bmag, t, theta), bmag, b_perp

    def current_sharing_temperature(self, b, i_op, theta=0.0, t_lo=4.0, t_hi=91.9):
        """T_cs where Ic(B, T_cs, theta) = i_op, by bisection (vectorized)."""
        b = np.asarray(b, dtype=float)
        lo = np.full(np.broadcast(b, theta, i_op).shape, t_lo)
        hi = np.full_like(lo, t_hi)
        for _ in range(60):
            mid = (lo + hi) / 2
            above = self.ic(b, mid, theta) > i_op
            lo = np.where(above, mid, lo)
            hi = np.where(above, hi, mid)
        return (lo + hi) / 2


def load_line_fraction(i_op, ic):
    """fraction of the critical surface used: I_op / Ic (1 means at Ic)."""
    return np.asarray(i_op) / np.asarray(ic)
