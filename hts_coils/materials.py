"""cryogenic material properties for a REBCO tape (copper stabilizer and
hastelloy substrate). sources and simplifications are stated per function;
the quench results inherit their uncertainty.
"""
import numpy as np

R_GAS = 8.314462618
LORENZ = 2.44e-8  # W ohm / K^2, sommerfeld value

_gl_x, _gl_w = np.polynomial.legendre.leggauss(200)


def _integrate_0_to(upper, f):
    """int_0^upper f(x) dx for an array of upper limits (gauss-legendre)."""
    upper = np.asarray(upper, dtype=float)[..., None]
    x = (upper / 2) * (_gl_x + 1)
    return (upper[..., 0] / 2) * np.sum(_gl_w * f(x), axis=-1)


# ---------------------------------------------------------------- copper
CU_DENSITY = 8960.0  # kg/m^3
_NIST_CU_CP = [-1.91844, -0.15973, 8.61013, -18.996, 21.9661, -12.7328, 3.54322, -0.3797]


def cu_specific_heat(t):
    """OFHC copper c_p (J/kg/K), NIST cryogenic materials database fit, 4-300 K.
    held at the 300 K value above 300 K (slightly low, so hot spots read slightly high)."""
    x = np.log10(np.clip(t, 4.0, 300.0))
    return 10 ** sum(c * x ** i for i, c in enumerate(_NIST_CU_CP))


def _bloch_gruneisen(t, theta_r=343.0):
    t = np.maximum(np.asarray(t, dtype=float), 1e-3)
    upper = np.minimum(theta_r / t, 80.0)

    def f(x):
        x = np.maximum(x, 1e-12)
        return x ** 5 / ((np.exp(x) - 1) * (1 - np.exp(-x)))

    return (t / theta_r) ** 5 * _integrate_0_to(upper, f)


_BG_273 = float(_bloch_gruneisen(273.15))
CU_RHO_273 = 1.54e-8  # ohm m


def cu_resistivity(t, rrr=100.0):
    """copper resistivity (ohm m): bloch-gruneisen phonon term with theta_R set to
    copper's debye temperature (343 K), scaled to 1.54e-8 ohm m at 273 K (matula 1979), plus a residual term set by RRR.
    magnetoresistance is neglected, which underestimates rho in field."""
    rho_ph = CU_RHO_273 * _bloch_gruneisen(t) / _BG_273
    return rho_ph + CU_RHO_273 / (rrr - 1)


# NIST cryogenic materials database, OFHC copper thermal conductivity (rev. 2010):
# log10 k = (a + c T^0.5 + e T + g T^1.5 + i T^2) / (1 + b T^0.5 + d T + f T^1.5 + h T^2),
# 4-300 K, 1-2% fit error, coefficients a..i per RRR
_NIST_CU_K = {
    50: (1.8743, -0.41538, -0.6018, 0.13294, 0.26426, -0.0219, -0.051276, 0.0014871, 0.003723),
    100: (2.2154, -0.47461, -0.88068, 0.13871, 0.29505, -0.02043, -0.04831, 0.001281, 0.003207),
    150: (2.3797, -0.4918, -0.98615, 0.13942, 0.30475, -0.019713, -0.046897, 0.0011969, 0.0029988),
    300: (1.357, 0.3981, 2.669, -0.1346, -0.6683, 0.01342, 0.05773, 0.0002147, 0.0),
    500: (2.8075, -0.54074, -1.2777, 0.15362, 0.36444, -0.02105, -0.051727, 0.0012226, 0.0030964),
}


def _nist_cu_k(t, rrr):
    a, b, c, d, e, f, g, h, i = _NIST_CU_K[rrr]
    s = np.sqrt(t)
    return 10 ** ((a + c * s + e * t + g * t ** 1.5 + i * t ** 2)
                  / (1 + b * s + d * t + f * t ** 1.5 + h * t ** 2))


def cu_conductivity(t, rrr=100.0):
    """copper thermal conductivity (W/m/K), zero field: the NIST OFHC fit for
    RRR = 50, 100, 150, 300 or 500 (4-300 K). above 300 K it is continued with the
    wiedemann-franz temperature dependence. wiedemann-franz alone would overestimate
    k by up to ~90% near 50 K for RRR 100. magnetoresistance is neglected."""
    if int(round(rrr)) not in _NIST_CU_K:
        raise ValueError(f"NIST copper k fit exists for RRR {sorted(_NIST_CU_K)}, not {rrr}")
    rrr = int(round(rrr))
    t = np.asarray(t, dtype=float)
    tc = np.clip(t, 4.0, 300.0)
    k = _nist_cu_k(tc, rrr)
    wf = LORENZ * t / cu_resistivity(t, rrr)
    wf300 = LORENZ * 300.0 / cu_resistivity(300.0, rrr)
    return np.where(t > 300.0, _nist_cu_k(300.0, rrr) * wf / wf300, k)


# ------------------------------------------------------------- hastelloy
HAST_DENSITY = 8890.0
HAST_MOLAR_MASS = 0.063  # kg/mol, mole-averaged atomic mass of C-276
HAST_RHO = 1.24e-6  # ohm m, nearly constant with temperature


def debye_heat_capacity(t, theta_d):
    """molar heat capacity (J/mol/K) of a debye solid."""
    t = np.maximum(np.asarray(t, dtype=float), 1e-3)

    def f(x):
        x = np.maximum(x, 1e-12)
        return x ** 4 * np.exp(-x) / (1 - np.exp(-x)) ** 2

    return 9 * R_GAS * (t / theta_d) ** 3 * _integrate_0_to(np.minimum(theta_d / t, 80.0), f)


def hastelloy_specific_heat(t):
    """rough hastelloy C-276 c_p (J/kg/K): debye term (theta_D = 400 K) plus an
    electronic term gamma T with gamma = 5 mJ/mol/K^2. this is an estimate (0.39
    J/g/K at 300 K against ~0.43 on datasheets, about 9% low; the debye term alone
    gives 0.36); it is the weakest input here."""
    t = np.asarray(t, dtype=float)
    return (debye_heat_capacity(t, 400.0) + 5e-3 * t) / HAST_MOLAR_MASS


def hastelloy_conductivity(t):
    """wiedemann-franz estimate; tiny next to copper, kept for completeness."""
    return LORENZ * np.asarray(t, dtype=float) / HAST_RHO
