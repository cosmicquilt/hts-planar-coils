"""run the Ic test-data checks on a synthetic campaign and write a report.

writes results/qa_results.csv, results/qa_overview.png, results/qa_flagged.png
and a self-contained results/qa_report.html (figures embedded).
usage: python scripts/qa_report.py [seed]
"""
import base64
import csv
import html
import io
import pathlib
import sys
import textwrap

import numpy as np

from hts_coils import plotstyle
from hts_coils.data_qa import EC_DEFAULT, analyze_campaign, synthetic_campaign

plt = plotstyle.apply()
OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0

records, truth = synthetic_campaign(seed=seed)
results = analyze_campaign(records)
flagged = [k for k, r in enumerate(results) if r.flags]

with open(OUT / "qa_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_id", "position_m", "ic_A", "n_value", "fit_r2", "baseline_offset_uV",
                "baseline_slope_nOhm", "flags", "injected_fault"])
    for k, r in enumerate(results):
        w.writerow([r.sample_id, r.position_m, f"{r.ic:.1f}", f"{r.n_value:.1f}", f"{r.fit_r2:.4f}",
                    f"{r.baseline_offset * 1e6:.2f}", f"{r.baseline_slope * 1e9:.1f}", "; ".join(r.flags),
                    truth.get(k, "")])

# ---- overview: Ic and n along the spool
pos = np.array([r.position_m for r in results])
ic = np.array([r.ic for r in results])
nv = np.array([r.n_value for r in results])
ok = np.array([not r.flags for r in results])
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for a_, y, label in [(ax[0], ic, "Ic (A), 1 uV/cm"), (ax[1], nv, "n-value")]:
    a_.plot(pos[ok], y[ok], "o", color=plotstyle.SERIES[0], label="passed")
    a_.plot(pos[~ok], y[~ok], "X", ms=9, color=plotstyle.SERIES[1], label="flagged")
    for k in flagged:
        if np.isfinite(y[k]):
            a_.annotate(results[k].sample_id, (pos[k], y[k]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    a_.set(xlabel="position along spool (m)", ylabel=label)
ok_ic = ic[ok]
ax[0].axhline(np.median(ok_ic), color=plotstyle.MUTED, lw=1, ls="--")
ax[0].set_title(f"Ic along the spool: median {np.median(ok_ic):.0f} A, "
                f"{100 * np.std(ok_ic) / np.mean(ok_ic):.1f}% spread (passed samples)")
ax[1].set_title("power-law index (low n can mean local damage)")
ax[1].set_ylim(0, max(45, np.nanmax(nv) + 3))
ax[0].legend(loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "qa_overview.png")

# ---- small multiples: raw V(I) for each flagged record
ncol = 3
nrow = int(np.ceil(len(flagged) / ncol))
fig, ax = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), squeeze=False)
for a_, k in zip(ax.ravel(), flagged):
    rec, res = records[k], results[k]
    a_.plot(rec.current, rec.voltage * 1e6, ".", ms=3, color=plotstyle.SERIES[0])
    a_.axhline(EC_DEFAULT * rec.tap_length * 1e6, color=plotstyle.MUTED, ls="--", lw=1)
    a_.set_title(f"{res.sample_id}: {textwrap.shorten(res.flags[0], 52, placeholder='...')}", fontsize=9)
    a_.set(xlabel="I (A)", ylabel="V (uV)")
for a_ in ax.ravel()[len(flagged):]:
    a_.axis("off")
fig.tight_layout()
fig.savefig(OUT / "qa_flagged.png")


def embed(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


rows = "\n".join(
    f"<tr><td>{html.escape(r.sample_id)}</td><td>{r.position_m:.0f}</td>"
    f"<td>{'' if not np.isfinite(r.ic) else f'{r.ic:.1f}'}</td>"
    f"<td>{'' if not np.isfinite(r.n_value) else f'{r.n_value:.1f}'}</td>"
    f"<td>{html.escape('; '.join(r.flags))}</td></tr>"
    for r in results if r.flags)
n_pass = int(ok.sum())
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Ic campaign QA report</title>
<style>
body {{ font-family: system-ui, sans-serif; color: #191919; max-width: 1100px; margin: 2em auto; padding: 0 1em; }}
.tiles {{ display: flex; gap: 1em; margin: 1em 0; }}
.tile {{ border: 1px solid #e6e6e6; border-radius: 6px; padding: .8em 1.2em; }}
.tile b {{ display: block; font-size: 1.6em; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9em; }}
td, th {{ border-bottom: 1px solid #e6e6e6; padding: .35em .6em; text-align: left; }}
img {{ max-width: 100%; }}
.note {{ color: #666666; font-size: .9em; }}
</style></head><body>
<h1>Ic test campaign: data-quality report</h1>
<p class="note">synthetic campaign (seed {seed}): {len(records)} short samples, 12 mm tape, 10 cm taps,
1 uV/cm criterion. faults were injected on purpose to test the checks; no measured data is shown.</p>
<div class="tiles">
<div class="tile"><b>{len(records)}</b>records</div>
<div class="tile"><b>{n_pass}</b>passed</div>
<div class="tile"><b>{len(flagged)}</b>flagged</div>
<div class="tile"><b>{np.median(ok_ic):.0f} A</b>median Ic (passed)</div>
</div>
<img src="{embed(OUT / 'qa_overview.png')}" alt="Ic and n-value along the spool, flagged samples marked">
<h2>flagged records</h2>
<table><tr><th>sample</th><th>position (m)</th><th>Ic (A)</th><th>n</th><th>flags</th></tr>
{rows}
</table>
<h2>raw V(I) of flagged records</h2>
<img src="{embed(OUT / 'qa_flagged.png')}" alt="raw voltage-current traces for each flagged record">
<p class="note">dashed line: criterion voltage. full table: qa_results.csv.</p>
</body></html>"""
(OUT / "qa_report.html").write_text(page, encoding="utf-8")
print(f"{len(flagged)} flagged of {len(records)}; injected faults: {sorted(truth.values())}")
