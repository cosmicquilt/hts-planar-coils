"""biot-savart, the semi-analytic winding-pack field and FEM against exact results."""
import numpy as np
import pytest
from scipy.special import ellipe, ellipk

from hts_coils.analytic import loop_field, straight_wire, thick_solenoid_on_axis, thin_solenoid_on_axis
from hts_coils.biot_savart import MU0, field_from_segments
from hts_coils.fem_axisym import AxisymmetricCoilFEM
from hts_coils.geometry import PancakeCoil, planar_array, rotation_to
from hts_coils.solenoid import cel, pack_field, sheet_field


def test_long_segment_matches_infinite_wire():
    b = field_from_segments([[0.05, 0, 0]], [[0, 0, -1e3]], [[0, 0, 1e3]], 100.0)
    assert b[0, 1] == pytest.approx(straight_wire(100.0, 0.05), rel=1e-6)
    assert abs(b[0, 0]) < 1e-15 and abs(b[0, 2]) < 1e-15


def test_polygon_loop_matches_elliptic_integrals_off_axis():
    coil = PancakeCoil(0.1, 0.1, 0.0, 1).build(nr=1, nz=1, n_seg=360)
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0, 0.3, 50), np.zeros(50), rng.uniform(-0.2, 0.2, 50)])
    pts = pts[np.hypot(pts[:, 0] - 0.1, pts[:, 2]) > 0.01]
    b = coil.field(pts, 250.0)
    br, bz = loop_field(0.1, 250.0, pts[:, 0], pts[:, 2])
    assert np.max(np.hypot(b[:, 0] - br, b[:, 2] - bz) / np.hypot(br, bz)) < 1e-6


def test_field_is_divergence_free():
    coil = PancakeCoil(0.08, 0.1, 0.012, 50, center=(0.02, -0.01, 0.0), normal=(0.3, 0.2, 1.0)).build(3, 2, 120)
    p = np.array([[0.05, 0.12, 0.07]])
    h = 1e-5
    div = 0.0
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        div += (coil.field(p + e, 1.0)[0, k] - coil.field(p - e, 1.0)[0, k]) / (2 * h)
    # |div B| against the natural scale |B| / L (L = 0.1 m, the coil size)
    assert abs(div) < 1e-6 * np.linalg.norm(coil.field(p, 1.0)) / 0.1


def test_rotated_coil_matches_axis_field():
    n = np.array([1.0, 2.0, 2.0]) / 3
    coil = PancakeCoil(0.1, 0.1, 0.0, 1, center=(0.1, 0.2, 0.3), normal=tuple(n)).build(1, 1, 720)
    p = np.array([0.1, 0.2, 0.3]) + 0.05 * n
    b = coil.field(p[None], 1.0)[0]
    assert np.dot(b, n) == pytest.approx(MU0 * 0.1 ** 2 / (2 * (0.1 ** 2 + 0.05 ** 2) ** 1.5), rel=1e-6)
    assert np.allclose(rotation_to(n) @ [0, 0, 1], n)


def test_cel_reduces_to_legendre_forms():
    for kc in (0.1, 0.5, 0.9):
        m = 1 - kc ** 2
        assert cel(kc, 1, 1, 1) == pytest.approx(ellipk(m), rel=1e-12)
        assert cel(kc, 1, 1, kc ** 2) == pytest.approx(ellipe(m), rel=1e-12)


def test_sheet_field_matches_stack_of_loops():
    a, half, k = 0.1, 0.025, 1e5
    zs = (np.arange(4000) + 0.5) / 4000 * 2 * half - half
    for rho, z in [(0.05, 0.01), (0.15, 0.04), (0.3, -0.2)]:
        br, bz = sheet_field(a, half, k, rho, z)
        lbr, lbz = loop_field(a, k * 2 * half / 4000, rho, z - zs)
        assert br == pytest.approx(lbr.sum(), rel=1e-5)
        assert bz == pytest.approx(lbz.sum(), rel=1e-5)
    assert sheet_field(a, half, k, 1e-9, 0.0)[1] == pytest.approx(
        thin_solenoid_on_axis(a, 2 * half, k * 2 * half, 1.0, 0.0), rel=1e-9)


def test_pack_field_on_axis_matches_thick_solenoid():
    j = 8e8
    z = np.array([0.0, 0.01, 0.05])
    _, bz = pack_field(0.08, 0.1, 0.012, j, np.full(3, 1e-7), z)
    assert np.allclose(bz, thick_solenoid_on_axis(0.08, 0.1, 0.012, j, z), rtol=1e-8)


@pytest.fixture(scope="module")
def pancake_fem():
    coil = PancakeCoil(0.08, 0.10, 0.012, 200)
    jj = coil.current_density(500.0)
    return coil, jj, AxisymmetricCoilFEM(coil.a1, coil.a2, coil.height, jj, h_fine=0.02 / 12, far_factor=24).solve()


def test_fem_on_axis_matches_thick_solenoid(pancake_fem):
    coil, jj, fem = pancake_fem
    z = np.linspace(0, 0.2, 21)
    ref = thick_solenoid_on_axis(coil.a1, coil.a2, coil.height, jj, z)
    assert np.max(np.abs(fem.on_axis(z) - ref)) / ref[0] < 1e-3


def test_fem_and_semi_analytic_agree_on_the_conductor(pancake_fem):
    """two independent methods for the field where the peak sits."""
    coil, jj, fem = pancake_fem
    pts, _ = coil.conductor_points(n_phi=1, n_edge=5)
    br, bz = pack_field(coil.a1, coil.a2, coil.height, jj, pts[:, 0], pts[:, 2])
    fr, fz = fem.field(pts[:, 0], pts[:, 2])
    assert np.max(np.hypot(fr - br, fz - bz)) / np.max(np.hypot(br, bz)) < 0.01


def test_filament_grid_converges_toward_semi_analytic():
    coil = PancakeCoil(0.08, 0.10, 0.012, 200)
    pts, _ = coil.conductor_points(n_phi=1, n_edge=5)
    br, bz = pack_field(coil.a1, coil.a2, coil.height, coil.current_density(1.0), pts[:, 0], pts[:, 2])
    errs = []
    for nr, nz in [(4, 3), (8, 6)]:
        b = coil.build(nr, nz, 180).field(pts, 1.0)
        errs.append(np.max(np.hypot(b[:, 0] - br, b[:, 2] - bz)) / np.max(np.hypot(br, bz)))
    assert errs[1] < 0.6 * errs[0]


def test_array_is_symmetric():
    coils = planar_array(3, 3, 0.25, a1=0.08, a2=0.1, height=0.012, n_turns=10)
    models = [c.build(2, 2, 90) for c in coils]
    p = np.array([[0.07, 0.0, 0.1], [-0.07, 0.0, 0.1], [0.0, 0.07, 0.1]])
    bz = sum(m.field(p, 1.0) for m in models)[:, 2]
    assert bz[0] == pytest.approx(bz[1], rel=1e-9) and bz[0] == pytest.approx(bz[2], rel=1e-9)
