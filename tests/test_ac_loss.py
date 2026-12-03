import numpy as np
import pytest

from hts_coils.ac_loss import (MU0, bean_slab_loss, norris_ellipse, norris_strip, slab_power_law,
                               strip_magnetization_loss)


def test_norris_limits():
    ic = 100.0
    c = MU0 * ic ** 2 / np.pi
    assert norris_strip(ic, 1e-3) == pytest.approx(c * 1e-12 / 6, rel=1e-3)
    assert norris_ellipse(ic, 1e-3) == pytest.approx(c * 1e-9 / 6, rel=1e-2)
    assert norris_strip(ic, 1 - 1e-12) == pytest.approx(c * (2 * np.log(2) - 1), rel=1e-6)
    assert norris_ellipse(ic, 1 - 1e-12) == pytest.approx(c / 2, rel=1e-6)


def test_brandt_indenbom_limits():
    ic, a = 300.0, 2e-3
    jcd = ic / (2 * a)
    hd = jcd / np.pi
    # low field: Q = (2/3) mu0 a^2 Jc d H^4 / Hd^3 ; high field: Q -> 4 mu0 a^2 Jc d H
    h = 1e-3 * hd
    assert strip_magnetization_loss(ic, a, MU0 * h) == pytest.approx(2 / 3 * MU0 * a ** 2 * jcd * h ** 4 / hd ** 3, rel=1e-4)
    h = 1e4 * hd
    assert strip_magnetization_loss(ic, a, MU0 * h) == pytest.approx(4 * MU0 * a ** 2 * jcd * h, rel=1e-3)


def test_bean_slab_is_continuous_at_full_penetration():
    jc, a = 1e8, 1e-3
    hp = jc * a
    assert bean_slab_loss(jc, a, hp * (1 - 1e-9)) == pytest.approx(bean_slab_loss(jc, a, hp * (1 + 1e-9)), rel=1e-6)


@pytest.mark.parametrize("ratio", [0.5, 2.0])
def test_power_law_slab_approaches_bean(ratio):
    jc, a = 1e8, 1e-3
    hp = jc * a
    q60 = slab_power_law(jc, a, ratio * hp, 50.0, n=60, nx=60, steps_per_cycle=1000)
    q15 = slab_power_law(jc, a, ratio * hp, 50.0, n=15, nx=60, steps_per_cycle=1000)
    ref = bean_slab_loss(jc, a, ratio * hp)
    assert abs(q60 / ref - 1) < 0.10
    assert abs(q60 / ref - 1) <= abs(q15 / ref - 1) + 0.005
