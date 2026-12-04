"""quench of a REBCO tape: 0d adiabatic hot spot and 1d normal-zone propagation.

everything is per unit length of conductor:
    C'(T)  heat capacity per length   (J/m/K)   = sum_i A_i rho_i c_i(T)
    K'(T)  conductance per length     (W m/K)   = sum_i A_i k_i(T)
    R'(T)  normal-state resistance    (ohm/m)   = 1 / sum_i (A_i / rho_i)

1d model (along the tape, adiabatic, symmetry at x = 0):
    C'(T) dT/dt = d/dx (K'(T) dT/dx) + q'(T, I) + heater(x, t)
with current sharing: the superconductor carries min(I, Ic(B, T)) and the
normal metals carry the rest, in parallel at one electric field
E = (I - Ic) R'. the heating is the full I E = I (I - Ic) R' (normal metal
plus flux flow in the superconductor) when I > Ic, else 0.

limits: no transverse (turn-to-turn) conduction, no cooling, no
magnetoresistance, field held fixed along the length. the hot-spot numbers are
for a single tape in isolation, which is the conservative end for temperature.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.sparse import diags

from . import materials as mat
from .critical_current import RebcoIc


# ------------------------------------------------------------- conductors
@dataclass
class ConstantConductor:
    """constant properties with heating switched on at T_t: the textbook case
    with an exact propagation speed, used to validate the solver."""

    c: float  # J/m/K
    k: float  # W m/K
    r: float  # ohm/m when normal
    t_t: float  # K, where joule heating switches on (wilson's theta_t; in a real tape between T_cs and T_c)
    width: float = 0.02  # K, smoothing of the heating step

    def heat_capacity(self, t):
        return np.full_like(np.asarray(t, dtype=float), self.c)

    def conductance(self, t):
        return np.full_like(np.asarray(t, dtype=float), self.k)

    def resistance(self, t):
        return np.full_like(np.asarray(t, dtype=float), self.r)

    def joule(self, t, i):
        s = 0.5 * (1 + np.tanh((np.asarray(t) - self.t_t) / self.width))
        return i ** 2 * self.r * s

    def efield(self, t, i):
        s = 0.5 * (1 + np.tanh((np.asarray(t) - self.t_t) / self.width))
        return i * self.r * s

    def wilson_velocity(self, i, t0):
        """wilson's adiabatic normal-zone speed, v = I/C' sqrt(R' K' / (T_t - T0)),
        i.e. (J / gamma C) sqrt(rho k / (theta_t - theta_0)). exact for constant properties."""
        return i / self.c * np.sqrt(self.r * self.k / (self.t_t - t0))


@dataclass
class RebcoTape:
    """a REBCO coated conductor: copper stabilizer plus hastelloy substrate.

    default: 12 mm wide, 2 x 20 um electroplated copper, 50 um hastelloy.
    the thin silver, buffer and REBCO layers are left out of C' and R'.
    """

    width: float = 12e-3
    cu_thickness: float = 40e-6
    hast_thickness: float = 50e-6
    rrr: float = 100.0
    b: float = 3.0  # T, local field magnitude
    theta: float = 0.0  # rad, from the c-axis
    ic_model: RebcoIc = field(default_factory=lambda: RebcoIc(ic_ref=3 * 700.0))

    @property
    def a_cu(self):
        return self.width * self.cu_thickness

    @property
    def a_hast(self):
        return self.width * self.hast_thickness

    def __post_init__(self):
        # properties are tabulated once (0.1 K steps); the solver interpolates
        self._t = np.arange(4.0, 600.0, 0.1)
        t = self._t
        self._c = (self.a_cu * mat.CU_DENSITY * mat.cu_specific_heat(t)
                   + self.a_hast * mat.HAST_DENSITY * mat.hastelloy_specific_heat(t))
        self._k = self.a_cu * mat.cu_conductivity(t, self.rrr) + self.a_hast * mat.hastelloy_conductivity(t)
        self._r = 1.0 / (self.a_cu / mat.cu_resistivity(t, self.rrr) + self.a_hast / mat.HAST_RHO)

    def heat_capacity(self, t):
        return np.interp(t, self._t, self._c)

    def conductance(self, t):
        return np.interp(t, self._t, self._k)

    def resistance(self, t):
        return np.interp(t, self._t, self._r)

    def ic(self, t):
        return self.ic_model.ic(self.b, t, self.theta)

    def joule(self, t, i):
        """heating per length (W/m): I E, which includes the flux-flow loss in the
        superconductor, not only the (I - Ic)^2 R' in the normal metals."""
        return np.abs(i) * self.efield(t, i)

    def efield(self, t, i):
        """electric field along the tape (V/m): the normal-metal share times R'."""
        return np.maximum(np.abs(i) - self.ic(t), 0.0) * self.resistance(t)

    def current_sharing_temperature(self, i):
        return float(self.ic_model.current_sharing_temperature(self.b, i, self.theta))


# ------------------------------------------------------------- 0d hot spot
def miits_curve(cond, t0, t_max=400.0, n=2000):
    """adiabatic integral F(T) = int_T0^T C'/R' dT (A^2 s), i.e. the
    int I^2 dt needed to heat the fully normal conductor from T0 to T."""
    t = np.linspace(t0, t_max, n)
    return t, cumulative_trapezoid(cond.heat_capacity(t) / cond.resistance(t), t, initial=0.0)


def hot_spot_temperature(cond, t0, i0, t_hold, tau, t_max=400.0):
    """hot spot when the full current flows for t_hold, then decays with time
    constant tau: int I^2 dt = I0^2 (t_hold + tau / 2)."""
    t, f = miits_curve(cond, t0, t_max)
    target = i0 ** 2 * (t_hold + tau / 2)
    return float(np.interp(target, f, t, right=np.inf))


# ------------------------------------------------------------- 1d model
@dataclass
class QuenchResult:
    x: np.ndarray
    t: np.ndarray
    temp: np.ndarray  # (n_t, n_x)
    current: np.ndarray
    voltage: np.ndarray
    t_detect: float

    def front_position(self, level):
        """position where T first drops below `level` (front of the normal zone)."""
        pos = np.zeros(len(self.t))
        for j, row in enumerate(self.temp):
            above = np.nonzero(row >= level)[0]
            if len(above) == 0:
                pos[j] = np.nan
                continue
            k = above[-1]
            if k + 1 < len(row):
                x0, x1, y0, y1 = self.x[k], self.x[k + 1], row[k], row[k + 1]
                pos[j] = x0 + (level - y0) * (x1 - x0) / (y1 - y0)
            else:
                pos[j] = self.x[-1]
        return pos

    def velocity(self, level, frac=(0.3, 0.8)):
        """least-squares front speed over the middle of the run."""
        pos = self.front_position(level)
        ok = np.isfinite(pos) & (pos > 0) & (pos < 0.9 * self.x[-1])
        tt, pp = self.t[ok], pos[ok]
        if len(tt) < 5:
            return np.nan
        lo, hi = tt[0] + frac[0] * (tt[-1] - tt[0]), tt[0] + frac[1] * (tt[-1] - tt[0])
        m = (tt >= lo) & (tt <= hi)
        return float(np.polyfit(tt[m], pp[m], 1)[0])


def simulate_1d(cond, i0, t0, length, n_cells, t_end, *, seed_length, seed_temp=None,
                heater_power=0.0, heater_time=0.0, v_detect=None, t_hold=0.0, tau=np.inf,
                n_out=200, rtol=1e-6, t_abort=500.0):
    """method-of-lines finite volumes on [0, length], symmetry at x = 0.

    start: T = seed_temp on [0, seed_length) (if given) and/or a heater of
    `heater_power` W/m over the seed length for `heater_time`. once the
    resistive voltage of the whole (mirrored) normal zone exceeds v_detect, the
    current is held for t_hold, then decays exponentially with time constant tau.
    the run stops early if the hot spot passes t_abort (K).
    """
    dx = length / n_cells
    x = (np.arange(n_cells) + 0.5) * dx
    seed = x < seed_length
    y0 = np.full(n_cells, float(t0))
    if seed_temp is not None:
        y0[seed] = seed_temp
    state = {"t_det": np.inf}

    def current(t):
        if t <= state["t_det"] + t_hold:
            return i0
        if np.isinf(tau):
            return i0
        return i0 * np.exp(-(t - state["t_det"] - t_hold) / tau)

    def rhs(t, temp, i):
        kf = cond.conductance(0.5 * (temp[1:] + temp[:-1]))
        flux = np.zeros(n_cells + 1)  # adiabatic / symmetric ends
        flux[1:-1] = -kf * (temp[1:] - temp[:-1]) / dx
        q = cond.joule(temp, i)
        if heater_power and t < heater_time:
            q = q + heater_power * seed
        return (-(flux[1:] - flux[:-1]) / dx + q) / cond.heat_capacity(temp)

    def voltage(temp, i):
        return 2 * dx * float(np.sum(cond.efield(temp, i)))

    sparsity = diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(n_cells, n_cells))
    t_eval = np.linspace(0, t_end, n_out)

    def detect(t, temp):
        return voltage(temp, i0) - v_detect

    detect.terminal = True
    detect.direction = 1

    def too_hot(t, temp):  # stop an unprotected run once the hot spot is past t_abort
        return np.max(temp) - t_abort

    too_hot.terminal = True
    too_hot.direction = 1

    events = [too_hot] + ([detect] if v_detect is not None else [])
    if v_detect is not None and voltage(y0, i0) >= v_detect:
        # already above threshold at the start: detected at t = 0
        sol = None
        ts, temps = [0.0], [y0]
        state["t_det"], y_det = 0.0, y0
    else:
        sol = solve_ivp(lambda t, y: rhs(t, y, i0), (0, t_end), y0, method="BDF", t_eval=t_eval,
                        jac_sparsity=sparsity, rtol=rtol, atol=1e-6, events=events)
        ts, temps = list(sol.t), list(sol.y.T)
        if v_detect is not None and sol.status == 1 and len(sol.t_events[1]):
            state["t_det"] = float(sol.t_events[1][0])
            y_det = sol.y_events[1][0]
    if np.isfinite(state["t_det"]):
        rest = t_eval[t_eval > state["t_det"]]
        sol2 = solve_ivp(lambda t, y: rhs(t, y, current(t)), (state["t_det"], t_end), y_det,
                         method="BDF", t_eval=rest, jac_sparsity=sparsity, rtol=rtol, atol=1e-6,
                         events=[too_hot])
        ts += list(sol2.t)
        temps += list(sol2.y.T)
    ts = np.array(ts)
    temps = np.array(temps)
    cur = np.array([current(t) for t in ts])
    volt = np.array([voltage(tp, c) for tp, c in zip(temps, cur)])
    return QuenchResult(x, ts, temps, cur, volt, state["t_det"])
