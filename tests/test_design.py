import numpy as np
import pytest

from hts_coils.critical_current import RebcoIc
from hts_coils.design import ArrayModel, fit_currents_capped, response_matrix
from hts_coils.geometry import planar_array


def test_ic_reference_point_and_scaling():
    ic = RebcoIc()
    assert ic.ic(ic.b_ref, ic.t_ref) == pytest.approx(ic.ic_ref)
    # senatore et al. scaling: B^-alpha and exp(-T/T*) below ~50 K
    assert ic.ic(10.0, 20.0) / ic.ic(5.0, 20.0) == pytest.approx(2 ** -ic.alpha, rel=1e-12)
    ratio = ic.ic(5.0, 30.0) / ic.ic(5.0, 20.0)
    # the smooth Tc cutoff shifts this by ~0.1% at 30 K (see critical_current.py)
    assert ratio == pytest.approx(np.exp(-10 / ic.t_star), rel=2e-3)
    # field in the tape plane (theta = 90 deg) costs less than field along c
    assert ic.ic(5.0, 20.0, np.pi / 2) > ic.ic(5.0, 20.0, 0.0)


def test_current_sharing_temperature_inverts_ic():
    ic = RebcoIc()
    tcs = ic.current_sharing_temperature(4.0, 900.0)
    assert ic.ic(4.0, tcs) == pytest.approx(900.0, rel=1e-6)


def test_conductor_field_is_linear_and_neighbours_converged():
    coils = planar_array(2, 1, 0.25, a1=0.08, a2=0.1, height=0.012, n_turns=100)
    coarse = ArrayModel(coils, nr=3, nz=2, n_seg=120, n_phi=24, n_edge=3)
    fine = ArrayModel(coils, nr=8, nz=6, n_seg=360, n_phi=24, n_edge=3)
    b1 = coarse.conductor_field([300.0, -200.0], 0)
    b2 = coarse.conductor_field([600.0, -400.0], 0)
    assert np.allclose(b2, 2 * b1)
    bf = fine.conductor_field([300.0, -200.0], 0)
    assert np.max(np.abs(b1 - bf)) < 1e-3 * np.max(np.abs(bf))


def test_capped_fit_respects_cap_and_recovers_reachable_target():
    coils = planar_array(3, 3, 0.25, a1=0.08, a2=0.1, height=0.012, n_turns=200)
    models = [c.build(2, 2, 90) for c in coils]
    xs = np.linspace(-0.15, 0.15, 9)
    gx, gy = np.meshgrid(xs, xs)
    tp = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.25)])
    a = response_matrix(models, tp)
    true = np.linspace(-300, 500, 9)
    cur = fit_currents_capped(a, a @ true, 1000.0)
    assert np.allclose(cur, true, rtol=1e-6, atol=1e-3)
    capped = fit_currents_capped(a, a @ (3 * true), 1000.0)
    assert np.max(np.abs(capped)) <= 1000.0 + 1e-9
