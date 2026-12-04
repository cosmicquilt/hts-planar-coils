"""field on the conductor and critical-current margin for an array of
planar pancake coils with independently set currents.

field at a conductor point of coil k = self-field of coil k (semi-analytic,
solenoid.pack_field) + field of every other coil (filament biot-savart).
self-field from filaments converges only to first order on the winding
surface; neighbours are far enough away that a coarse filament grid is
accurate (checked in tests/test_design.py).
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from .critical_current import RebcoIc
from .geometry import PancakeCoil, rotation_to
from .solenoid import pack_field


_SELF_CACHE = {}


@dataclass
class ConductorReport:
    name: str
    current: float
    b_peak: float  # |B| max on the conductor (T)
    b_perp_peak: float  # max field component along the tape normal (T)
    ic_min: float  # A, lowest Ic on the conductor at the operating temperature
    load_fraction: float  # |I| / ic_min
    t_cs: float  # K, lowest current-sharing temperature
    hoop_stress: float  # Pa, largest tensile J_e B_z r (each turn carries its own load)


class ArrayModel:
    def __init__(self, coils, nr=3, nz=2, n_seg=120, n_phi=72, n_edge=7):
        self.coils = coils
        self.filament_models = [c.build(nr, nz, n_seg) for c in coils]
        self.points, self.normals, self.self_per_amp = [], [], []
        for c in coils:
            p, n = c.conductor_points(n_phi=n_phi, n_edge=n_edge)
            self.points.append(p)
            self.normals.append(n)
            self.self_per_amp.append(self._self_field_per_amp(c, p))
        self._per_amp = {}

    @staticmethod
    def _self_field_per_amp(coil, points):
        """self-field (global vectors) per ampere of terminal current."""
        rot = rotation_to(coil.normal)
        local = (points - np.asarray(coil.center)) @ rot  # inverse rotation
        r = np.hypot(local[:, 0], local[:, 1])
        z = local[:, 2]
        rz = np.round(np.stack([r, z], axis=1), 12)
        uniq, inv = np.unique(rz, axis=0, return_inverse=True)
        key = (coil.a1, coil.a2, coil.height, coil.n_turns, uniq.tobytes())
        if key not in _SELF_CACHE:  # identical coils share one self-field
            _SELF_CACHE[key] = pack_field(coil.a1, coil.a2, coil.height, coil.current_density(1.0),
                                          uniq[:, 0], uniq[:, 1])
        br, bz = _SELF_CACHE[key]
        br, bz = br[inv], bz[inv]
        phi = np.arctan2(local[:, 1], local[:, 0])
        b_local = np.stack([br * np.cos(phi), br * np.sin(phi), bz], axis=1)
        return b_local @ rot.T

    def per_amp(self, k):
        """(n_coils, n_points, 3): field on coil k's conductor per ampere in each coil.
        the problem is linear in the currents, so this is computed once."""
        if k not in self._per_amp:
            mats = []
            for j, m in enumerate(self.filament_models):
                mats.append(self.self_per_amp[k] if j == k else m.field_per_amp(self.points[k]))
            self._per_amp[k] = np.stack(mats)
        return self._per_amp[k]

    def conductor_field(self, currents, k):
        return np.einsum("j,jpc->pc", np.asarray(currents, dtype=float), self.per_amp(k))

    def report(self, currents, ic_model: RebcoIc, t_op):
        out = []
        for k, coil in enumerate(self.coils):
            b = self.conductor_field(currents, k)
            ic, bmag, bperp = ic_model.ic_vector(b, self.normals[k], t_op)
            i_op = abs(currents[k])
            j = int(np.argmin(ic))
            if i_op > 0:
                t_cs = float(np.min(ic_model.current_sharing_temperature(bmag, i_op,
                             np.arccos(np.clip(bperp / np.maximum(bmag, 1e-30), 0, 1)))))
            else:
                t_cs = np.inf
            rot = rotation_to(coil.normal)
            local = (self.points[k] - np.asarray(coil.center)) @ rot
            r = np.hypot(local[:, 0], local[:, 1])
            bz_local = (b @ rot)[:, 2]
            # tensile (outward) hoop load only; inward (compressive) loading is not hoop tension
            hoop = max(float(np.max(coil.current_density(currents[k]) * bz_local * r)), 0.0)
            out.append(ConductorReport(coil.name, currents[k], float(bmag.max()), float(bperp.max()),
                                       float(ic[j]), i_op / float(ic[j]), t_cs, hoop))
        return out


def response_matrix(coils_filaments, points, component=2):
    """field component at `points` per ampere in each coil: (n_points, n_coils)."""
    return np.stack([m.field_per_amp(points)[:, component] for m in coils_filaments], axis=1)


def fit_currents(a_mat, target, reg):
    """tikhonov least squares: min |A I - b|^2 + reg^2 |I|^2 (scaled by |A|)."""
    scale = np.linalg.norm(a_mat, 2)
    n = a_mat.shape[1]
    lhs = np.vstack([a_mat, reg * scale * np.eye(n)])
    rhs = np.concatenate([target, np.zeros(n)])
    return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def fit_currents_capped(a_mat, target, i_cap):
    """best least-squares match with every coil current inside [-i_cap, i_cap]."""
    return lsq_linear(a_mat, target, bounds=(-i_cap, i_cap), method="bvls").x
