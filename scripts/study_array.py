"""design study: a 3 x 3 array of planar REBCO pancakes with independent currents.

1. field shaping: choose the nine currents (least squares with every current
   held inside a cap) so that B_z on a target plane follows a prescribed
   pattern, and trace the trade-off
   between how well the pattern is matched and how hard the conductor is pushed.
2. operating-current scan with all coils equal: peak field, Ic load fraction,
   current-sharing temperature and hoop stress.

geometry, temperature and tape data are assumptions, listed in results/array_study.json.
"""
import json
import pathlib
import time

import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter

from hts_coils import plotstyle
from hts_coils.critical_current import RebcoIc
from hts_coils.design import ArrayModel, fit_currents_capped, response_matrix
from hts_coils.geometry import planar_array

plt = plotstyle.apply()
OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

PITCH, A1, A2, HEIGHT, TURNS = 0.25, 0.08, 0.10, 0.012, 200
T_OP = 20.0
I_MAX = 1200.0  # A per tape, a cap set for the study
IC = RebcoIc(ic_ref=3 * 700.0)  # 12 mm tape = 3 x the 4 mm reference (illustrative)

coils = planar_array(3, 3, PITCH, a1=A1, a2=A2, height=HEIGHT, n_turns=TURNS)
t0 = time.time()
model = ArrayModel(coils)

# ---- target: B_z = B0 + G x on a plane 25 cm (one pitch) above the array
z_t = 0.25
xs = np.linspace(-0.15, 0.15, 21)
gx, gy = np.meshgrid(xs, xs)
tp = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z_t)])
B0, G = 0.05, 0.15  # T, T/m
target = B0 + G * tp[:, 0]
amat = response_matrix(model.filament_models, tp)

caps = np.arange(400, 1801, 100.0)
sweep = []
for cap in caps:
    cur = fit_currents_capped(amat, target, cap)
    achieved = amat @ cur
    rep = model.report(cur, IC, T_OP)
    sweep.append({
        "current_cap": float(cap),
        "rms_err_pct": float(100 * np.sqrt(np.mean((achieved - target) ** 2)) / np.sqrt(np.mean(target ** 2))),
        "max_abs_current": float(np.max(np.abs(cur))),
        "max_load_fraction": float(max(r.load_fraction for r in rep)),
        "min_t_cs": float(min(r.t_cs for r in rep)),
        "max_hoop_MPa": float(max(r.hoop_stress for r in rep) / 1e6),
        "max_b_peak": float(max(r.b_peak for r in rep)),
        "currents": [float(c) for c in cur],
    })
design = next(s_ for s_ in sweep if s_["current_cap"] == I_MAX)
cur = np.array(design["currents"])
rep = model.report(cur, IC, T_OP)
achieved = amat @ cur

# ---- operating-current scan, all coils equal
scan = []
for i_op in np.linspace(100, 2000, 20):
    rr = model.report([i_op] * 9, IC, T_OP)
    worst = max(rr, key=lambda r: r.load_fraction)
    scan.append({"I": float(i_op), "b_peak": worst.b_peak, "b_perp_peak": worst.b_perp_peak,
                 "load_fraction": worst.load_fraction, "t_cs": min(r.t_cs for r in rr),
                 "hoop_MPa": max(r.hoop_stress for r in rr) / 1e6})

# ---- figure 1: target, achieved, currents
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
vmin, vmax = target.min(), target.max()
for a_, data, title in [(ax[0], target, "target B_z (T)"),
                        (ax[1], achieved, f"achieved B_z, rms error {design['rms_err_pct']:.1f}%")]:
    pcm = a_.pcolormesh(gx * 100, gy * 100, data.reshape(gx.shape), cmap="Blues", vmin=vmin, vmax=vmax, shading="auto")
    for c in coils:
        for rad in (A1, A2):
            a_.add_patch(plt.Circle((c.center[0] * 100, c.center[1] * 100), rad * 100, fill=False, ec="#666666", lw=0.8))
    a_.set(aspect="equal", xlabel="x (cm)", title=title, xlim=(-36, 36), ylim=(-36, 36))
    a_.grid(False)
ax[0].set_ylabel("y (cm)")
fig.colorbar(pcm, ax=ax[:2], shrink=0.85, label="B_z at z = 25 cm (T)")
err = (achieved - target).reshape(gx.shape)
lim = np.abs(err).max()
pcm = ax[2].pcolormesh(gx * 100, gy * 100, err * 1e3, cmap="RdBu_r", vmin=-lim * 1e3, vmax=lim * 1e3, shading="auto")
for c, i_k, r_k in zip(coils, cur, rep):
    ax[2].add_patch(plt.Circle((c.center[0] * 100, c.center[1] * 100), A2 * 100, fill=False, ec="#666666", lw=0.8))
    ax[2].text(c.center[0] * 100, c.center[1] * 100, f"{i_k:+.0f} A\n{100 * r_k.load_fraction:.0f}% Ic",
               ha="center", va="center", fontsize=8)
ax[2].set(aspect="equal", xlabel="x (cm)", title="error (mT); coil current and load", xlim=(-36, 36), ylim=(-36, 36))
ax[2].grid(False)
fig.colorbar(pcm, ax=ax[2], shrink=0.85, label="achieved - target (mT)")
fig.savefig(OUT / "array_field_shaping.png")

# ---- figure 2: what the cap buys and what it costs (one measure per panel)
caps_ = [s_["current_cap"] for s_ in sweep]
panels = [
    ("rms_err_pct", "rms error vs target (%)", "(a) field match", True),
    ("max_load_fraction", "worst I / Ic at 20 K (%)", "(b) critical-current load", False),
    ("min_t_cs", "lowest current-sharing T (K)", "(c) temperature margin", False),
    ("max_hoop_MPa", "J B r hoop stress (MPa)", "(d) hoop stress, turns unsupported", False),
]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a_, (key, ylabel, title, logy), color in zip(ax, panels, plotstyle.SERIES):
    vals = [s_[key] * (100 if key == "max_load_fraction" else 1) for s_ in sweep]
    a_.plot(caps_, vals, "o-", color=color, ms=5)
    dv = design[key] * (100 if key == "max_load_fraction" else 1)
    a_.plot(I_MAX, dv, "o", ms=12, mfc="none", color=plotstyle.TEXT)
    a_.annotate(f"{dv:.3g}", (I_MAX, dv), xytext=(10, 8),
                textcoords="offset points", fontsize=9)
    a_.set(xlabel="current cap per tape (A)", ylabel=ylabel, title=title)
    if logy:
        a_.set_yscale("log")
        a_.yaxis.set_major_formatter(ScalarFormatter())
        a_.yaxis.set_minor_formatter(NullFormatter())
        a_.set_yticks([1, 2, 5, 10, 20, 50])
ax[2].axhline(T_OP, color=plotstyle.MUTED, ls="--", lw=1)
ax[2].text(caps_[0], T_OP + 1.5, "operating 20 K", fontsize=8, color=plotstyle.MUTED)
fig.suptitle("capped least-squares fit of the nine currents; circled: design point (1200 A cap)", y=1.02, fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "array_tradeoffs.png")

summary = {
    "assumptions": {
        "array": "3 x 3 coplanar circular pancakes", "pitch_m": PITCH, "a1_m": A1, "a2_m": A2,
        "height_m": HEIGHT, "turns": TURNS, "T_op_K": T_OP, "current_cap_at_design_point_A": I_MAX,
        "tape": "12 mm REBCO, Ic(20 K, 5 T, B||c) = 2100 A (illustrative), alpha 0.7, T* 25 K, gamma 3",
        "target": f"B_z = {B0} T + {G} T/m * x on z = {z_t} m, |x|,|y| <= 0.15 m",
    },
    "design_point": {**{k: v for k, v in design.items()},
                     "coils": [r.__dict__ for r in rep]},
    "current_cap_sweep": sweep,
    "uniform_current_scan": scan,
    "seconds": round(time.time() - t0, 1),
}
(OUT / "array_study.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps({k: summary[k] for k in ("assumptions", "seconds")}, indent=1))
print("design", {k: v for k, v in design.items() if k != "currents"})
for r in rep:
    print(r)
