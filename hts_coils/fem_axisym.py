"""axisymmetric magnetostatic finite elements (scikit-fem), as an independent
cross-check of the filamentary biot-savart model.

unknown: the poloidal flux psi = r A_phi. ampere's law becomes

    delta* psi = r d/dr( (1/r) dpsi/dr ) + d2psi/dz2 = -mu0 r J_phi,

the same delta* operator as the grad-shafranov equation. divided by r, it is a
weighted laplacian with weak form

    int (1/r) grad psi . grad v  dr dz  =  int mu0 J_phi v  dr dz.

B_r = -(1/r) dpsi/dz, B_z = (1/r) dpsi/dr. the coil is symmetric about z = 0, so
only z >= 0 is meshed (dpsi/dz = 0 there is the natural boundary condition).
psi = 0 on the axis and on a far boundary; truncating the open domain is the
main modeling error and is measured in scripts/validate_fields.py by moving
that boundary.
"""
import numpy as np
from skfem import Basis, BilinearForm, ElementTriP2, LinearForm, MeshTri, condense, solve

MU0 = 4e-7 * np.pi


def _graded(breaks, h_fine, far, growth=1.15):
    """1d nodes: spacing h_fine up to the last break, then geometric growth to `far`."""
    nodes = [0.0]
    for lo, hi in zip([0.0] + list(breaks[:-1]), breaks):
        n = max(int(np.ceil((hi - lo) / h_fine)), 1)
        nodes.extend(np.linspace(lo, hi, n + 1)[1:])
    h = h_fine
    while nodes[-1] < far:
        h *= growth
        nodes.append(min(nodes[-1] + h, far))
    return np.unique(np.array(nodes))


class AxisymmetricCoilFEM:
    def __init__(self, a1, a2, height, current_density, h_fine=None, far_factor=12.0, refine_box=1.6):
        self.a1, self.a2, self.b = a1, a2, height / 2
        self.j = current_density
        h_fine = h_fine or (a2 - a1) / 12
        far = far_factor * a2
        r_nodes = _graded([a1, a2, refine_box * a2], h_fine, far)
        z_nodes = _graded([self.b, refine_box * a2], h_fine, far)
        self.mesh = MeshTri.init_tensor(r_nodes, z_nodes)
        self.basis = Basis(self.mesh, ElementTriP2())
        self.far = far

    def solve(self):
        a1, a2, b, jj = self.a1, self.a2, self.b, self.j

        @BilinearForm
        def lhs(u, v, w):
            return (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) / w.x[0]

        @LinearForm
        def rhs(v, w):
            r, z = w.x
            inside = (r > a1) & (r < a2) & (z < b)
            return MU0 * jj * inside * v

        k = lhs.assemble(self.basis)
        f = rhs.assemble(self.basis)
        dofs = self.basis.get_dofs(lambda x: (x[0] < 1e-12) | (x[0] > self.far - 1e-9) | (x[1] > self.far - 1e-9))
        self.psi = solve(*condense(k, f, D=dofs))
        return self

    def flux(self, r, z):
        pts = np.vstack([np.ravel(r), np.abs(np.ravel(z))])
        out = np.empty(pts.shape[1])
        for i in range(0, pts.shape[1], 500):  # the point locator is memory-hungry
            out[i:i + 500] = self.basis.probes(pts[:, i:i + 500]) @ self.psi
        return out.reshape(np.shape(r))

    def field(self, r, z, delta=None):
        """(B_r, B_z) by central differences of the P2 flux (delta << element size)."""
        r = np.asarray(r, dtype=float)
        z = np.asarray(z, dtype=float)
        d = delta or (self.a2 - self.a1) * 1e-4
        sign = np.sign(z) + (z == 0)
        za = np.abs(z)
        rr = np.maximum(r, d)
        dpsi_dr = (self.flux(rr + d, za) - self.flux(np.maximum(rr - d, 0), za)) / (rr + d - np.maximum(rr - d, 0))
        zp, zm = za + d, np.maximum(za - d, 0)
        dpsi_dz = (self.flux(rr, zp) - self.flux(rr, zm)) / (zp - zm)
        return -dpsi_dz / rr * sign, dpsi_dr / rr

    def on_axis(self, z, r_eps=None):
        """B_z on the axis from psi ~ B_z r^2 / 2 near r = 0."""
        r0 = r_eps or self.a1 * 0.02
        return 2 * self.flux(np.full_like(np.asarray(z, dtype=float), r0), z) / r0 ** 2
