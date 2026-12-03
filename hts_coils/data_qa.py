"""short-sample Ic test data: fit Ic and n-value, flag data-quality problems.

a typical incoming-tape or coil test campaign records V(I) ramps. this module
fits each ramp with the electric-field criterion (1 uV/cm by default) and a
power law V ~ (I/Ic)^n, and flags records that should not be trusted as-is.

the campaign generator makes synthetic data with known faults injected, so
the checks can be tested against ground truth. no measured data is used here.
"""
from dataclasses import dataclass, field

import numpy as np

EC_DEFAULT = 1e-4  # V/m = 1 uV/cm


@dataclass
class Record:
    sample_id: str
    position_m: float  # location along the tape spool
    current: np.ndarray  # A
    voltage: np.ndarray  # V
    tap_length: float = 0.10  # m
    daq_range: float = 200e-6  # V, the voltage channel's full scale


@dataclass
class Result:
    sample_id: str
    position_m: float
    ic: float = np.nan
    n_value: float = np.nan
    fit_r2: float = np.nan
    baseline_offset: float = np.nan
    baseline_slope: float = np.nan
    flags: list = field(default_factory=list)


# ---------------------------------------------------------------- analysis
def analyze_record(rec, ec=EC_DEFAULT, n_min_points=20, max_baseline_ohm=20e-9, min_r2=0.99):
    res = Result(rec.sample_id, rec.position_m)
    i = np.asarray(rec.current, dtype=float)
    v = np.asarray(rec.voltage, dtype=float)

    bad = ~np.isfinite(v) | ~np.isfinite(i)
    if bad.any():
        res.flags.append(f"missing samples ({bad.sum()})")
    # a tap that stops reporting often reads exactly 0 for a run of samples
    zero_run = _longest_run(np.isclose(v, 0.0, atol=0) & (i > 0.3 * np.nanmax(i)))
    if zero_run >= 5:
        res.flags.append(f"voltage dropout ({zero_run} samples at exactly 0 V)")
        bad |= np.isclose(v, 0.0, atol=0) & (i > 0.3 * np.nanmax(i))
    sat = np.abs(v) >= 0.999 * rec.daq_range
    if sat.sum() >= 3:
        res.flags.append("voltage saturated at DAQ full scale")
        bad |= sat
    if np.any(np.diff(i[np.isfinite(i)]) < -0.002 * np.nanmax(i)):
        res.flags.append("current not monotonic (ramp glitch)")
    i, v = i[~bad], v[~bad]
    if len(i) < n_min_points:
        res.flags.append("too few usable points")
        return res
    order = np.argsort(i, kind="stable")
    i, v = i[order], v[order]

    # linear baseline from the low-current part: thermal emf offset + any
    # ohmic contribution (current-lead contact, joint) between the taps
    low = i < 0.5 * i.max()
    c1, c0 = np.polyfit(i[low], v[low], 1)
    res.baseline_offset, res.baseline_slope = c0, c1
    if abs(c1) > max_baseline_ohm:
        res.flags.append(f"ohmic baseline {c1 * 1e9:.0f} nOhm between taps")
    vs = v - (c0 + c1 * i)

    vc = ec * rec.tap_length
    above = np.nonzero(vs >= vc)[0]
    if len(above) == 0:
        res.flags.append("criterion not reached (ramp stopped early)")
        return res
    k = above[0]
    if k == 0:
        res.flags.append("criterion exceeded at first point")
        return res
    res.ic = float(np.interp(vc, [vs[k - 1], vs[k]], [i[k - 1], i[k]]))

    # power-law fit between 0.1 Vc and the top of the ramp
    m = (vs > 0.1 * vc) & (i > 0)
    if m.sum() < 5:
        res.flags.append("too few points in the transition for an n-value fit")
        return res
    x, y = np.log(i[m]), np.log(vs[m])
    slope, icpt = np.polyfit(x, y, 1)
    pred = slope * x + icpt
    res.n_value = float(slope)
    res.fit_r2 = float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    if res.fit_r2 < min_r2:
        res.flags.append(f"poor power-law fit (R2 = {res.fit_r2:.3f}), noisy or distorted transition")
    return res


def batch_checks(results, z_thresh=3.5, n_low=15.0):
    """campaign-level checks: duplicate ids, Ic outliers (robust z), low n-values."""
    ids = [r.sample_id for r in results]
    for r in results:
        if ids.count(r.sample_id) > 1:
            r.flags.append("duplicate sample id")
    ic = np.array([r.ic for r in results])
    good = np.isfinite(ic)
    med = np.median(ic[good])
    mad = 1.4826 * np.median(np.abs(ic[good] - med))
    for r in results:
        if np.isfinite(r.ic):
            z = (r.ic - med) / mad
            if abs(z) > z_thresh:
                r.flags.append(f"Ic outlier (robust z = {z:+.1f})")
        if np.isfinite(r.n_value) and r.n_value < n_low:
            r.flags.append(f"low n-value ({r.n_value:.1f}), possible local damage")
    return results


def analyze_campaign(records, **kw):
    return batch_checks([analyze_record(r, **kw) for r in records])


def _longest_run(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


# ---------------------------------------------------------------- synthetic data
FAULTS = {
    "dropout": "voltage dropout",
    "saturated": "voltage saturated",
    "stopped_early": "criterion not reached",
    "damaged": "low n-value",
    "ic_outlier": "Ic outlier",
    "ohmic": "ohmic baseline",
    "glitch": "current not monotonic",
    "duplicate": "duplicate sample id",
    "noisy": "poor power-law fit",
}


def synthetic_campaign(n_samples=40, seed=0, ic_mean=450.0, ic_cv=0.03, n_mean=30.0, tap=0.10):
    """V(I) ramps for samples cut along a tape spool (77 K, self field style).

    returns (records, truth): truth maps sample index -> injected fault key.
    """
    rng = np.random.default_rng(seed)
    vc = EC_DEFAULT * tap
    faulty = rng.choice(np.arange(1, n_samples), size=len(FAULTS), replace=False)
    truth = dict(zip(faulty.tolist(), FAULTS.keys()))
    records = []
    for s in range(n_samples):
        fault = truth.get(s)
        ic = ic_mean * (1 + ic_cv * rng.standard_normal())
        n = n_mean + 2.0 * rng.standard_normal()
        noise = 0.15e-6
        r_ohm = 0.0
        i_top = 1.055  # ramps stop a few Vc past the criterion
        if fault == "damaged":
            n, ic = 10.0, ic * 0.97
        if fault == "ic_outlier":
            ic *= 0.80
        if fault == "noisy":
            noise = 1.5e-6
        if fault == "ohmic":
            r_ohm = 60e-9
        if fault == "stopped_early":
            i_top = 0.92
        i = np.linspace(0, i_top * ic, 220)
        if fault == "glitch":
            i[150:] -= 0.03 * ic
        v = vc * (np.maximum(i, 0) / ic) ** n + r_ohm * i
        v += rng.normal(0, 1.5e-6) + noise * rng.standard_normal(i.size)  # thermal emf + noise
        daq = 200e-6
        if fault == "saturated":
            daq = 25e-6
        v = np.clip(v, -daq, daq)
        if fault == "dropout":
            v[170:185] = 0.0
        sid = f"S{s:03d}"
        if fault == "duplicate":
            sid = f"S{s - 1:03d}"
        records.append(Record(sid, position_m=5.0 * s, current=i, voltage=v, tap_length=tap, daq_range=daq))
    return records, truth
