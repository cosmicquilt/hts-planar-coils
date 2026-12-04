"""ac loss: analytic strip formulas, a numerical check against bean, and one
design estimate for the array.

writes results/ac_loss.png and results/ac_loss.json.
"""
import json
import pathlib

import numpy as np
from matplotlib.ticker import NullFormatter

from hts_coils import plotstyle
from hts_coils.ac_loss import (MU0, bean_slab_loss, norris_ellipse, norris_strip, slab_power_law,
                               strip_magnetization_loss)
from hts_coils.critical_current import RebcoIc

plt = plotstyle.apply()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
summary = {}

WIDTH = 12e-3
IC_MODEL = RebcoIc(ic_ref=3 * 700.0)
IC = float(IC_MODEL.ic(6.0, 20.0, 0.0))  # 12 mm tape at the design point's field, 20 K

# ---- numerical slab vs bean
jc, a = 1e8, 1e-3
hp = jc * a
slab = []
for ratio in (0.5, 2.0):
    for n in (15, 30, 60, 120):
        q = slab_power_law(jc, a, ratio * hp, 50.0, n=n)
        slab.append({"Hm_over_Hp": ratio, "n": n, "Q_over_bean": q / float(bean_slab_loss(jc, a, ratio * hp))})
        print(slab[-1])
summary["slab_vs_bean"] = {"Jc_A_per_m2": jc, "half_thickness_m": a, "freq_Hz": 50.0, "Ec_V_per_m": 1e-4,
                           "runs": slab}

# ---- design estimate: 1% current trim at 1 Hz on the array design point
design = json.loads((OUT / "array_study.json").read_text())["design_point"]
coils = design["coils"]
turn_length = 2 * np.pi * 0.09
tape_per_coil = 200 * turn_length
rows = []
total = 0.0
for c in coils:
    b_perp = c["b_perp_peak"]
    db = 0.01 * b_perp  # field ripple amplitude seen by the tape (upper end: peak b_perp)
    ic_local = c["ic_min"]
    q_mag = float(strip_magnetization_loss(ic_local, WIDTH / 2, db))  # J/m per cycle
    q_tr = float(norris_strip(ic_local, 0.01 * abs(c["current"]) / ic_local))  # ripple of transport current
    p = (q_mag + q_tr) * tape_per_coil * 1.0  # W at 1 Hz
    total += p
    rows.append({"coil": c["name"], "I": c["current"], "dB_perp_mT": 1e3 * db, "Q_mag_J_per_m": q_mag,
                 "Q_transport_J_per_m": q_tr, "P_W_at_1Hz": p})
# cross-section average: self-field B_r (the component normal to the tape) at the
# midpoints of a grid through the winding pack, weighted by turn length (2 pi r).
# each grid cell is treated as a strip in its own uniform ripple, which is a rough
# estimate: the real B_r varies across each tape's width (antisymmetric about the
# mid-plane), and DC transport current, dynamic resistance and shielding by
# neighbouring turns are left out.
from hts_coils.solenoid import pack_field  # noqa: E402

A1, A2, H = 0.08, 0.10, 0.012
NR, NZ = 20, 24
r_mid = A1 + (np.arange(NR) + 0.5) * (A2 - A1) / NR
z_mid = -H / 2 + (np.arange(NZ) + 0.5) * H / NZ
rg, zg = np.meshgrid(r_mid, z_mid)
w_r = rg.ravel() / rg.mean()  # turn-length weight
br_per_amp, _ = pack_field(A1, A2, H, 200 / ((A2 - A1) * H), rg.ravel(), zg.ravel())
total_avg = 0.0
for row, c in zip(rows, coils):
    db_local = 0.01 * abs(c["current"]) * np.abs(br_per_amp)
    q_local = strip_magnetization_loss(c["ic_min"], WIDTH / 2, np.maximum(db_local, 1e-12))
    p_avg = float(np.mean(q_local * w_r)) * tape_per_coil * 1.0
    row["P_W_at_1Hz_cross_section_avg"] = p_avg
    total_avg += p_avg
summary["ripple_estimate"] = {
    "assumption": "1% sinusoidal ripple on every coil current at 1 Hz; each tape sees 1% of its coil's peak "
                  "perpendicular field everywhere (upper-end); thin-strip critical state, no shielding by "
                  "neighbouring turns, Jc frozen at the local DC value",
    "tape_length_per_coil_m": tape_per_coil, "coils": rows, "total_W_peak_field_bound": total,
    "total_W_cross_section_avg": total_avg,
    "note": "average uses the self-field only (neighbour ripple neglected) and Ic at the coil's worst point"}

# ---- figure
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
i = np.logspace(-2, np.log10(0.99), 100)
ax[0].loglog(i, norris_strip(IC, i), label="thin strip")
ax[0].loglog(i, norris_ellipse(IC, i), label="elliptical")
ax[0].loglog(i, MU0 * IC ** 2 / np.pi * i ** 4 / 6, ":", color=plotstyle.MUTED, lw=1.2, label="low-i limits (i^4, i^3)")
ax[0].loglog(i, MU0 * IC ** 2 / np.pi * i ** 3 / 6, ":", color=plotstyle.MUTED, lw=1.2)
ax[0].set(xlabel="I_peak / Ic", ylabel="loss per cycle (J/m)", ylim=(1e-9, 1),
          title=f"(a) norris transport loss, Ic = {IC:.0f} A")
ax[0].legend()
bm = np.logspace(-4, 0, 100)
q = strip_magnetization_loss(IC, WIDTH / 2, bm)
jcd = IC / WIDTH
bd = MU0 * jcd / np.pi
ax[1].loglog(bm * 1e3, q, color=plotstyle.SERIES[0], label="halse / brandt-indenbom")
ax[1].loglog(bm * 1e3, 4 * MU0 * (WIDTH / 2) ** 2 * jcd * (bm / MU0), ":", color=plotstyle.MUTED, lw=1.2,
             label="full-penetration limit")
ax[1].axvline(bd * 1e3, color=plotstyle.MUTED, ls="--", lw=1)
ax[1].text(bd * 1e3 * 1.1, 1e-7, f"B_d = {bd * 1e3:.0f} mT", fontsize=8, color=plotstyle.MUTED)
ax[1].set(xlabel="perpendicular field amplitude (mT)", ylabel="loss per cycle (J/m)",
          title="(b) 12 mm strip in a perpendicular ac field", ylim=(1e-12, 10))
ax[1].legend(loc="upper left")
for k, ratio in enumerate((0.5, 2.0)):
    rr = [s for s in slab if s["Hm_over_Hp"] == ratio]
    ax[2].plot([s["n"] for s in rr], [100 * (s["Q_over_bean"] - 1) for s in rr], "o-", color=plotstyle.SERIES[k],
               label=f"H_m = {ratio} H_p")
ax[2].axhline(0, color=plotstyle.MUTED, lw=1)
ax[2].set(xscale="log", xlabel="power-law index n (E ~ J^n)", ylabel="numerical vs bean (%)",
          title="(c) 1d H-formulation slab -> bean as n grows")
ax[2].set_xticks([15, 30, 60, 120], labels=["15", "30", "60", "120"])
ax[2].xaxis.set_minor_formatter(NullFormatter())
ax[2].legend()
fig.tight_layout()
fig.savefig(OUT / "ac_loss.png")
(OUT / "ac_loss.json").write_text(json.dumps(summary, indent=2, default=float))
print("Ic", IC, "B_d mT", bd * 1e3)
print("ripple W: bound", total, "avg", total_avg)
