"""quench study for one REBCO tape at the array's design point.

1. solver check against wilson's exact adiabatic propagation speed.
2. normal-zone propagation speed vs operating current (12 mm tape, 6 T, 20 K).
3. protected quench: detection threshold vs peak temperature (1d model), and
   the 0d adiabatic hot-spot estimate for the same dump.
4. hot spot vs time-to-dump for three copper thicknesses (0d).

writes results/quench.png and results/quench.json.
"""
import json
import pathlib

import numpy as np

from hts_coils import plotstyle
from hts_coils.quench import ConstantConductor, RebcoTape, hot_spot_temperature, simulate_1d

plt = plotstyle.apply()
OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
summary = {}

# ---- 1. wilson check
cc = ConstantConductor(c=0.5, k=0.01, r=1e-3, t_t=30.0)
i_w, t0 = 300.0, 20.0
v_exact = cc.wilson_velocity(i_w, t0)
wil = []
for n in (125, 250, 500, 1000):
    res_w = simulate_1d(cc, i_w, t0, length=1.0, n_cells=n, t_end=0.8 / v_exact, seed_length=0.1, seed_temp=40.0, n_out=100)
    wil.append({"cells": n, "v_numeric": res_w.velocity(cc.t_t), "rel_err": res_w.velocity(cc.t_t) / v_exact - 1})
summary["wilson_check"] = {"v_exact_m_per_s": v_exact, "runs": wil,
                           "case": "C'=0.5 J/m/K, K'=0.01 W m/K, R'=1e-3 ohm/m, I=300 A, T_t=30 K, T0=20 K"}

# ---- 2. propagation speed vs current
B, T_OP = 6.0, 20.0
tape = RebcoTape(b=B)
ic20 = float(tape.ic(T_OP))
nzp = []
for frac in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    i = frac * ic20
    tcs = tape.current_sharing_temperature(i)
    r = simulate_1d(tape, i, T_OP, length=0.6, n_cells=600, t_end=1.5, seed_length=0.03, seed_temp=tcs + 20, n_out=300)
    nzp.append({"I": i, "I_over_Ic": frac, "T_cs": tcs, "v_m_per_s": r.velocity(tcs)})

# ---- 3. protected quench at the design current
I_DES = 1200.0
tcs = tape.current_sharing_temperature(I_DES)
HOLD, TAU = 0.010, 0.020  # s: validation + switch delay, dump time constant
prot = []
runs = {}
for vth in (0.01, 0.1, 0.3, 1.0):
    r = simulate_1d(tape, I_DES, T_OP, length=0.6, n_cells=600, t_end=0.3, seed_length=0.03, seed_temp=tcs + 20,
                    n_out=600, v_detect=vth, t_hold=HOLD, tau=TAU)
    t_hot_0d = hot_spot_temperature(tape, tcs + 20, I_DES, r.t_detect + HOLD, TAU, t_max=600.0)
    prot.append({"v_detect_V": vth, "t_detect_ms": 1e3 * r.t_detect, "T_hot_1d": float(r.temp.max()),
                 "T_hot_0d_adiabatic_from_seed_T": t_hot_0d})
    runs[vth] = r

# ---- 4. hot spot vs time to dump, copper thickness
holds = np.linspace(0, 0.1, 41)
cu_curves = {}
for cu in (20e-6, 40e-6, 80e-6):
    tp = RebcoTape(b=B, cu_thickness=cu)
    cu_curves[cu] = [hot_spot_temperature(tp, T_OP, I_DES, h, TAU, t_max=600.0) for h in holds]

summary["tape"] = {"width_mm": 12, "cu_um": 40, "hastelloy_um": 50, "RRR": 100, "B_T": B, "T_op_K": T_OP,
                   "Ic_at_T_op_A": ic20}
summary["nzp_vs_current"] = nzp
summary["protection"] = {"I_A": I_DES, "T_cs_K": tcs, "hold_s": HOLD, "tau_s": TAU, "runs": prot}
summary["hot_spot_vs_hold"] = {"hold_s": holds.tolist(),
                               **{f"cu_{int(c * 1e6)}um": v for c, v in cu_curves.items()}}

# ---- figure
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
r_w = simulate_1d(cc, i_w, t0, length=1.0, n_cells=500, t_end=0.8 / v_exact, seed_length=0.1, seed_temp=40.0, n_out=60)
pos = r_w.front_position(cc.t_t)
ax[0].plot(r_w.t, 0.1 + v_exact * (r_w.t - r_w.t[np.nanargmin(np.abs(pos - 0.3))]) + (0.3 - 0.1),
           color=plotstyle.SERIES[0], label=f"exact slope, {v_exact:.2f} m/s")
ax[0].plot(r_w.t[::3], pos[::3], "o", color=plotstyle.SERIES[1], label="1d solver (500 cells)")
ax[0].set(xlabel="time (s)", ylabel="front position (m)", title="(a) solver vs wilson's exact speed", ylim=(0, 1))
ax[0].legend()
ax[1].plot([n["I_over_Ic"] * 100 for n in nzp], [n["v_m_per_s"] * 100 for n in nzp], "o-", color=plotstyle.SERIES[0])
ax[1].set(xlabel=f"I / Ic (%), Ic = {ic20:.0f} A at {T_OP:.0f} K, {B:.0f} T",
          ylabel="propagation speed (cm/s)", title="(b) normal-zone speed along the tape")
for k, (vth, r) in enumerate(runs.items()):
    ax[2].plot(1e3 * r.t, r.temp.max(axis=1), color=plotstyle.SERIES[k], label=f"detect at {1e3 * vth:.0f} mV")
ax[2].set(xlabel="time (ms)", ylabel="hot-spot temperature (K)", xlim=(0, 120),
          title=f"(c) protected quench, {I_DES:.0f} A, dump {1e3 * HOLD:.0f} ms after detection")
ax[2].legend()
for k, (cu, curve) in enumerate(cu_curves.items()):
    ax[3].plot(1e3 * holds, curve, color=plotstyle.SERIES[k], label=f"{cu * 1e6:.0f} um copper")
ax[3].axhline(200, color=plotstyle.MUTED, ls="--", lw=1)
ax[3].text(1, 207, "200 K reference", fontsize=8, color=plotstyle.MUTED)
ax[3].set(xlabel="time at full current before the dump (ms)", ylabel="adiabatic hot spot (K)", ylim=(20, 400),
          title=f"(d) 0d hot spot, {I_DES:.0f} A, tau = {1e3 * TAU:.0f} ms")
ax[3].legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "quench.png")
(OUT / "quench.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary["wilson_check"], indent=1, default=float))
print(json.dumps(nzp, indent=1, default=float))
print(json.dumps(summary["protection"], indent=1, default=float))
