import numpy as np
import pytest

from hts_coils.data_qa import EC_DEFAULT, FAULTS, Record, analyze_campaign, analyze_record, synthetic_campaign


def test_clean_power_law_recovers_ic_and_n():
    i = np.linspace(0, 1.05 * 400, 300)
    v = EC_DEFAULT * 0.1 * (i / 400) ** 28 + 2e-6 + 5e-9 * i
    res = analyze_record(Record("x", 0.0, i, v))
    assert res.ic == pytest.approx(400.0, rel=2e-3)
    assert res.n_value == pytest.approx(28.0, rel=0.05)
    assert res.flags == []


@pytest.mark.parametrize("seed", range(6))
def test_every_injected_fault_is_flagged_and_clean_records_pass(seed):
    records, truth = synthetic_campaign(seed=seed)
    results = analyze_campaign(records)
    dup_partner = {k - 1 for k, f in truth.items() if f == "duplicate"}
    for k, r in enumerate(results):
        if k in truth:
            assert any(FAULTS[truth[k]] in f for f in r.flags), (truth[k], r.flags)
        elif k not in dup_partner:
            assert r.flags == [], (k, r.flags)
