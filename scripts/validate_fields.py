"""magnetostatics validation: biot-savart and FEM against analytic results.

writes results/validation_fields.png, results/fem_field_map.png and
results/validation_fields.json.
"""
import json
import pathlib
import time

import numpy as np
from matplotlib.ticker import NullFormatter

from hts_coils import plotstyle
from hts_coils.analytic import loop_field, thick_solenoid_on_axis
from hts_coils.biot_savart import field_from_segments, segments_from_polyline
from hts_coils.fem_axisym import AxisymmetricCoilFEM
from hts_coils.geometry import PancakeCoil
from hts_coils.solenoid import pack_field

plt = plotstyle.apply()
OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
summary = {}

# ---- 1. circular loop: polygon convergence against the elliptic-integral field
a, current = 0.1, 1000.0
rng = np.random.default_rng(1)
pts = np.column_stack([rng.uniform(0.0, 0.25, 200), np.zeros(200), rng.uniform(-0.15, 0.15, 200)])
dist = np.hypot(pts[:, 0] - a, pts[:, 2])
pts = pts[dist > 0.01]  # stay 1 cm off the wire
br_ref, bz_ref = loop_field(a, current, pts[:, 0], pts[:, 2])
b_ref = np.hypot(br_ref, bz_ref)
nsegs = [16, 32, 64, 128, 256, 512]
err_plain, err_area = [], []
for n in nsegs:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for radius, store in [(a, err_plain), (a * np.sqrt(2 * np.pi / (n * np.sin(2 * np.pi / n))), err_area)]:
        poly = np.column_stack([radius * np.cos(t), radius * np.sin(t), np.zeros(n)])
        b = field_from_segments(pts, *segments_from_polyline(poly), current)
        store.append(float(np.max(np.hypot(b[:, 0] - br_ref, b[:, 2] - bz_ref) / b_ref)))
summary["loop_polygon"] = {"n_segments": nsegs, "max_rel_err_vertices_on_circle": err_plain,
                           "max_rel_err_equal_area": err_area, "n_points": int(len(pts))}

# ---- 2. thick pancake: FEM and semi-analytic self-field on the conductor
coil = PancakeCoil(0.08, 0.10, 0.012, 200)
i_op = 500.0
jj = coil.current_density(i_op)
cp, _ = coil.conductor_points(n_phi=1, n_edge=9)
r_c, z_c = cp[:, 0], cp[:, 2]
br_s, bz_s = pack_field(coil.a1, coil.a2, coil.height, jj, r_c, z_c)
b_s = np.hypot(br_s, bz_s)
fem_runs = []
fem_map = None
for h_div, far in [(6, 24), (12, 24), (24, 24), (48, 48)]:
    t0 = time.time()
    fem = AxisymmetricCoilFEM(coil.a1, coil.a2, coil.height, jj, h_fine=0.02 / h_div, far_factor=far).solve()
    fr, fz = fem.field(r_c, z_c)
    z_ax = np.linspace(0, 0.3, 61)
    ax_err = np.max(np.abs(fem.on_axis(z_ax) - thick_solenoid_on_axis(coil.a1, coil.a2, coil.height, jj, z_ax)))
    fem_runs.append({
        "h_fine_mm": 20 / h_div, "far_boundary_m": far * coil.a2, "nodes": int(fem.mesh.p.shape[1]),
        "max_conductor_diff_over_peak": float(np.max(np.hypot(fr - br_s, fz - bz_s)) / b_s.max()),
        "peak_B_fem": float(np.hypot(fr, fz).max()),
        "max_on_axis_err_over_center": float(ax_err / thick_solenoid_on_axis(coil.a1, coil.a2, coil.height, jj, 0.0)),
        "seconds": round(time.time() - t0, 1)})
    print(fem_runs[-1])
    if h_div == 24:
        fem_map = fem
summary["pancake"] = {"a1": coil.a1, "a2": coil.a2, "height": coil.height, "turns": coil.n_turns,
                      "current_A": i_op, "J_e_A_per_mm2": jj / 1e6, "peak_B_semi_analytic": float(b_s.max()),
                      "fem": fem_runs}

# filament-grid convergence on the same conductor points (why the self-field is semi-analytic)
fil = []
for nr, nz in [(2, 2), (4, 3), (8, 6), (16, 12)]:
    b = coil.build(nr, nz, n_seg=360).field(cp, i_op)
    fil.append({"nr": nr, "nz": nz, "max_diff_over_peak": float(np.max(np.hypot(b[:, 0] - br_s, b[:, 2] - bz_s)) / b_s.max())})
summary["filament_grid_on_conductor"] = fil

# ---- figure: three validation panels
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].loglog(nsegs, err_plain, "o-", label="vertices on circle")
ax[0].loglog(nsegs, err_area, "s-", label="equal-area polygon")
ax[0].set(xlabel="segments per loop", ylabel="max |B - B_exact| / |B_exact|",
          title="(a) loop vs elliptic-integral field")
ax[0].set_xticks(nsegs, labels=[str(n) for n in nsegs])
ax[0].xaxis.set_minor_formatter(NullFormatter())
ax[0].legend()
h = [r["h_fine_mm"] for r in fem_runs]
ax[1].loglog(h, [r["max_conductor_diff_over_peak"] for r in fem_runs], "o-", label="FEM vs semi-analytic")
nfil = [f["nr"] for f in fil]
ax[1].loglog([20 / n for n in nfil], [f["max_diff_over_peak"] for f in fil], "s-", label="filament grid vs semi-analytic")
ax[1].set(xlabel="element / filament spacing (mm)", ylabel="max |dB| on conductor / B_peak",
          title="(b) field on the winding surface")
ax[1].legend()
z_ax = np.linspace(-0.3, 0.3, 121)
ref = thick_solenoid_on_axis(coil.a1, coil.a2, coil.height, jj, z_ax)
ax[2].plot(z_ax * 100, ref, color=plotstyle.SERIES[0], label="exact (thick solenoid)")
zz = z_ax[::6]
ax[2].plot(zz * 100, fem.on_axis(zz), "o", color=plotstyle.SERIES[1], label="FEM")
bs = coil.build(8, 6, 360).field(np.column_stack([0 * zz, 0 * zz, zz]), i_op)[:, 2]
ax[2].plot(zz * 100, bs, "s", mfc="none", color=plotstyle.SERIES[2], label="biot-savart filaments")
ax[2].set(xlabel="z on axis (cm)", ylabel="B_z (T)", title="(c) on-axis field, 200 turns x 500 A")
ax[2].legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "validation_fields.png")

# ---- FEM field map in the r-z plane
rr, zz2 = np.meshgrid(np.linspace(0.001, 0.2, 200), np.linspace(-0.08, 0.08, 120))
fr, fz = fem_map.field(rr.ravel(), zz2.ravel())
bm = np.hypot(fr, fz).reshape(rr.shape)
psi = fem_map.flux(rr.ravel(), np.abs(zz2.ravel())).reshape(rr.shape)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
pc = ax.pcolormesh(rr * 100, zz2 * 100, bm, cmap="Blues", shading="auto")
ax.contour(rr * 100, zz2 * 100, psi, 14, colors="#666666", linewidths=0.7)
ax.add_patch(plt.Rectangle((coil.a1 * 100, -coil.height * 50), (coil.a2 - coil.a1) * 100, coil.height * 100,
                           fill=False, ec=plotstyle.SERIES[1], lw=2))
ax.set(xlabel="r (cm)", ylabel="z (cm)", aspect="equal",
       title=f"FEM |B| and flux surfaces, one pancake at 500 A (peak {b_s.max():.2f} T on the conductor)")
ax.grid(False)
fig.colorbar(pc, ax=ax, label="|B| (T)", shrink=0.8)
fig.savefig(OUT / "fem_field_map.png")

(OUT / "validation_fields.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "fem"}, indent=1)[:3000])
