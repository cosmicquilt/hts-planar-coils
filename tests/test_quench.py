import numpy as np
import pytest

from hts_coils import materials as mat
from hts_coils.quench import ConstantConductor, RebcoTape, hot_spot_temperature, miits_curve, simulate_1d


def test_copper_properties_are_sensible():
    # NIST OFHC fit and bloch-gruneisen resistivity against textbook values
    assert mat.cu_specific_heat(300.0) == pytest.approx(385, rel=0.02)
    assert mat.cu_specific_heat(20.0) == pytest.approx(7.5, rel=0.05)
    assert mat.cu_resistivity(293.0) == pytest.approx(1.70e-8, rel=0.03)
    assert mat.cu_resistivity(4.0, rrr=100) == pytest.approx(1.54e-8 / 99, rel=0.01)
    # the README quotes the hastelloy estimate as about 9% below the ~427 J/kg/K
    # datasheet value at room temperature; keep that sentence true
    assert 1 - mat.hastelloy_specific_heat(300.0) / 427.0 == pytest.approx(0.094, abs=0.01)


def test_current_sharing_heating_is_i_times_e():
    # superconductor and normal metals share one electric field, so the heating
    # is I E, not (I - Ic)^2 R'
    tape = RebcoTape()
    t = np.linspace(20.0, 120.0, 51)
    i = 1200.0
    assert np.allclose(tape.joule(t, i), i * tape.efield(t, i))
    ic = tape.ic(t)
    sharing = (ic > 0) & (ic < i)
    assert np.all(tape.joule(t, i)[sharing] > ((i - ic) ** 2 * tape.resistance(t))[sharing])
    # above Tc it is the plain normal-state I^2 R'
    assert tape.joule(95.0, i) == pytest.approx(i ** 2 * tape.resistance(95.0), rel=1e-9)


def test_copper_conductivity_is_the_nist_fit():
    # NIST OFHC RRR = 100: about 2420 W/m/K at 20 K and 1005 at 50 K; the lorenz
    # ratio k rho / T approaches the sommerfeld value near room temperature
    assert mat.cu_conductivity(20.0, 100) == pytest.approx(2423, rel=0.01)
    assert mat.cu_conductivity(50.0, 100) == pytest.approx(1005, rel=0.01)
    lorenz_300 = mat.cu_conductivity(300.0, 100) * mat.cu_resistivity(300.0, 100) / 300.0
    assert lorenz_300 == pytest.approx(2.3e-8, rel=0.06)


def test_1d_front_speed_matches_wilson():
    cc = ConstantConductor(c=0.5, k=0.01, r=1e-3, t_t=30.0)
    v = cc.wilson_velocity(300.0, 20.0)
    res = simulate_1d(cc, 300.0, 20.0, length=1.0, n_cells=400, t_end=0.8 / v, seed_length=0.1, seed_temp=40.0, n_out=80)
    assert res.velocity(cc.t_t) == pytest.approx(v, rel=0.01)


def test_energy_is_conserved_without_heating():
    cc = ConstantConductor(c=0.5, k=0.01, r=1e-3, t_t=1e9)  # never normal
    res = simulate_1d(cc, 300.0, 20.0, length=0.5, n_cells=200, t_end=2.0, seed_length=0.05, seed_temp=60.0, n_out=10)
    e0, e1 = res.temp[0].sum(), res.temp[-1].sum()
    assert e1 == pytest.approx(e0, rel=1e-6)


def test_miits_matches_constant_property_closed_form():
    cc = ConstantConductor(c=0.5, k=0.01, r=1e-3, t_t=30.0)
    t, f = miits_curve(cc, 20.0, 200.0)
    assert f[-1] == pytest.approx(0.5 / 1e-3 * 180.0, rel=1e-9)
    t_hot = hot_spot_temperature(cc, 20.0, 100.0, 0.5, 0.2, t_max=1000.0)
    assert t_hot == pytest.approx(20.0 + 100.0 ** 2 * (0.5 + 0.1) * 1e-3 / 0.5, rel=1e-3)


def test_hot_spot_bound_exceeds_1d_result():
    tape = RebcoTape(b=6.0)
    tcs = tape.current_sharing_temperature(1200.0)
    r = simulate_1d(tape, 1200.0, 20.0, length=0.3, n_cells=300, t_end=0.2, seed_length=0.03, seed_temp=tcs + 20,
                    n_out=200, v_detect=0.1, t_hold=0.01, tau=0.02)
    bound = hot_spot_temperature(tape, tcs + 20, 1200.0, r.t_detect + 0.01, 0.02, t_max=600.0)
    assert np.isfinite(r.t_detect) and r.temp.max() < bound
