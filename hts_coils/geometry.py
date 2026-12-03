"""planar coil geometry: winding packs as filament grids, plus sample points
on the conductor where peak field and critical-current margin are checked.

a planar pancake coil of REBCO tape: the tape's broad face is perpendicular
to the coil plane, so the tape normal (the REBCO c-axis) points along the
in-plane normal of the winding path. the axial height of the winding pack is
the tape width.
"""
from dataclasses import dataclass

import numpy as np

from .biot_savart import Coil


def rotation_to(normal):
    """rotation matrix taking the local z axis onto `normal`."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, n)
    c = float(np.dot(z, n))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


@dataclass
class PancakeCoil:
    """a circular pancake (single or double) of REBCO tape.

    a1, a2: inner and outer winding radius (m); height: tape width or
    pancake stack height (m); n_turns: total turns; center, normal: placement.
    """

    a1: float
    a2: float
    height: float
    n_turns: int
    center: tuple = (0.0, 0.0, 0.0)
    normal: tuple = (0.0, 0.0, 1.0)
    name: str = ""

    @property
    def area(self):
        return (self.a2 - self.a1) * self.height

    def current_density(self, current):
        """engineering current density over the winding pack (A/m^2)."""
        return self.n_turns * current / self.area

    def _to_global(self, local):
        return local @ rotation_to(self.normal).T + np.asarray(self.center, dtype=float)

    def build(self, nr=6, nz=4, n_seg=180):
        """filament model: an nr x nz grid of filaments at cell centers."""
        rs = self.a1 + (np.arange(nr) + 0.5) * (self.a2 - self.a1) / nr
        zs = -self.height / 2 + (np.arange(nz) + 0.5) * self.height / nz
        t = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
        # polygon whose segment midpoints, not vertices, sit on the circle keeps
        # the enclosed area close to pi r^2; use the equal-area radius instead
        corr = np.sqrt(2 * np.pi / (n_seg * np.sin(2 * np.pi / n_seg)))
        filaments = []
        for r in rs:
            for z in zs:
                loc = np.stack([r * corr * np.cos(t), r * corr * np.sin(t), np.full_like(t, z)], axis=1)
                filaments.append(self._to_global(loc))
        return Coil(filaments, self.n_turns, name=self.name)

    def conductor_points(self, n_phi=72, n_edge=7):
        """points on the surface of the winding pack, with the local tape normal.

        returns points (k, 3) and unit tape normals (k, 3). the peak field on a
        pancake sits on this boundary (inner edge for |B|, the top and bottom
        corners for the field component normal to the tape).
        """
        phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
        s = np.linspace(0, 1, n_edge)
        rz = []
        for u in s:  # inner, outer, bottom, top edges of the cross-section
            rz.append((self.a1, -self.height / 2 + u * self.height))
            rz.append((self.a2, -self.height / 2 + u * self.height))
            rz.append((self.a1 + u * (self.a2 - self.a1), -self.height / 2))
            rz.append((self.a1 + u * (self.a2 - self.a1), self.height / 2))
        rz = np.unique(np.round(np.array(rz), 12), axis=0)
        pts, nrm = [], []
        for r, z in rz:
            pts.append(np.stack([r * np.cos(phi), r * np.sin(phi), np.full_like(phi, z)], axis=1))
            nrm.append(np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], axis=1))
        rot = rotation_to(self.normal)
        return self._to_global(np.concatenate(pts)), np.concatenate(nrm) @ rot.T


def planar_array(nx, ny, pitch, **coil_kwargs):
    """an nx x ny array of identical coplanar pancakes centered on the origin."""
    coils = []
    for j in range(ny):
        for i in range(nx):
            x = (i - (nx - 1) / 2) * pitch
            y = (j - (ny - 1) / 2) * pitch
            coils.append(PancakeCoil(center=(x, y, 0.0), name=f"c{j}{i}", **coil_kwargs))
    return coils
