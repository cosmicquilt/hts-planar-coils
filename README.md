# hts-planar-coils: modeling an array of planar REBCO coils

python tools for the first-pass analysis of a high-temperature superconducting
(REBCO) magnet built from flat pancake coils with independently set currents:
field on the conductor, critical-current and temperature margin, quench
propagation and hot spot, ac loss, and a data-quality checker for Ic test
campaigns. every model is checked against an exact or independent result
before it is used for a design number, and the checks run as tests
(`pytest`, 34 tests, about 30 s).

the design case is a 3 x 3 array of identical circular pancakes whose nine
currents are chosen to shape the field on a plane above the array. geometry,
tape data and operating point are assumptions (listed below), not any real
magnet.

![field shaping with nine independently driven coils: target, achieved field, and the error with each coil's current and critical-current load](results/array_field_shaping.png)

## what is in it

| module | what it does | checked against |
|---|---|---|
| `biot_savart.py`, `geometry.py` | closed-form straight-segment biot-savart; coils as filament grids in any position and orientation | infinite wire, elliptic-integral loop field, div B = 0, symmetry |
| `solenoid.py` | semi-analytic field of a rectangular winding pack anywhere, including on and inside the conductor (derby & olbert sheet field, integrated over the build) | stack of loops, exact thick-solenoid axis field |
| `fem_axisym.py` | axisymmetric magnetostatic finite elements (scikit-fem, P2) for the flux psi = r A_phi | exact axis field; the semi-analytic field on the winding surface |
| `critical_current.py` | REBCO Ic(B, T, theta), current-sharing temperature, load fraction | the published scaling it implements |
| `design.py` | field on every conductor of the array, Ic margin, J B r hoop stress, capped least-squares current fit | linearity, neighbour-field convergence, exact recovery of a reachable target |
| `materials.py`, `quench.py` | copper and hastelloy properties; 0d adiabatic hot spot; 1d normal-zone propagation with current sharing, detection and dump | wilson's exact propagation speed, energy conservation, closed-form adiabatic integral |
| `ac_loss.py` | norris transport loss, halse / brandt-indenbom strip magnetization loss, bean slab, and a numerical 1d H-formulation with a power-law E(J) | low- and high-amplitude limits; the H-formulation converges to bean as n grows |
| `data_qa.py` | fits Ic (1 uV/cm) and n-value to V(I) ramps and flags bad records | a synthetic campaign with nine kinds of injected faults |

## 1. magnetostatics, and why the self-field is semi-analytic

![validation: polygon loops vs the elliptic-integral field; FEM and filament grids vs the semi-analytic field on the winding surface; on-axis field from all three methods](results/validation_fields.png)

- **(a)** a circular filament drawn as a polygon converges as N^-2 when the
  vertices sit on the circle. scaling the polygon to enclose the same area
  (one line in `geometry.py`) makes it converge about as N^-4: 1e-5 relative error at
  64 segments, 2e-9 at 512.
- **(b)** the peak field sits on the surface of the winding pack, which is
  exactly where a filament grid is worst: the nearest filament is half a cell
  away, so the error falls only linearly with filament spacing (23% at 2 x 2
  filaments, 1.4% at 16 x 12). so each coil's own field is computed
  semi-analytically (`solenoid.py`), and filaments are used only for the
  field from neighbouring coils, which are far enough away that a 3 x 2 grid
  is within 0.1% of an 8 x 6 one (`tests/test_design.py`).
- the FEM is an independent check of that semi-analytic field. on the
  conductor surface of a 200-turn, 500 A pancake (peak 2.71 T) the largest
  difference falls from 2.0% to 0.5%, 0.14% and 0.03% as the mesh is refined
  from 3.3 mm to 0.42 mm, i.e. second-order convergence onto the same answer.
  on the axis the FEM matches the exact thick-solenoid formula to about 1e-4
  on the finest mesh.
- the axisymmetric FEM solves delta* psi = -mu0 r J_phi for the flux
  psi = r A_phi. delta* is the grad-shafranov operator, the same one in my
  [grad-shafranov pinn](https://github.com/cosmicquilt/grad-shafranov-pinn).
  truncating the open domain at a far boundary is its main modeling error,
  measured by moving that boundary (`scripts/validate_fields.py`).

![FEM field magnitude and flux contours around one pancake](results/fem_field_map.png)

## 2. array design study

nine coplanar pancakes (inner radius 8 cm, outer 10 cm, 12 mm tape, 200 turns,
25 cm pitch), 20 K. target: B_z = 0.05 T + 0.15 T/m x on a 30 x 30 cm patch
of the plane 25 cm (one pitch) above the array. the currents come from least
squares with every current held inside a cap. at each cap the code computes
the field at about 1,700 points on every coil's winding surface, and from it
the worst Ic, current-sharing temperature and hoop stress.

![how the current cap trades field accuracy against critical-current load, temperature margin and hoop stress](results/array_tradeoffs.png)

at the 1200 A design point:

| | |
|---|---|
| rms field error vs target | 1.75% (1.27% is the floor with uncapped currents) |
| peak field on any conductor | 6.47 T (5.07 T along the tape normal) |
| worst load fraction I/Ic at 20 K | 58% (three right-hand coils) |
| lowest current-sharing temperature | 33.6 K, a 13.6 K margin |
| J B r hoop stress | 517 MPa |

the target plane sits one pitch away for a reason: closer in, the field is
lumpy between coils, and nine coils cannot make it smooth. with uncapped
currents the same patch can be matched to 1.3% at 25 cm but only to 18% at
15 cm. the
error, load, temperature margin and stress all move together with the cap, so
choosing the cap is a real trade-off. the stress number assumes each turn
carries its own hoop load, with no help from neighbouring turns or a support
structure. that is usually conservative for a thick winding, but screening
currents (not modeled) can raise the local stress above it. 517 MPa is below
the measured irreversible limits of hastelloy-substrate tapes (690 to 820 MPa
at 77 K and 750 to 840 MPa at 4.2 K, 19 T; barth et al., supercond. sci.
technol. 28, 045011, 2015, who also find no differences between tapes below
600 MPa), but close enough that reinforcement would normally be added, so the mechanical design matters
as much as Ic here.

**the critical-current model.** senatore et al. (supercond. sci. technol. 29,
014002, 2016) measured REBCO tape from six manufacturers. their Jc follows
Jc = Jc0 exp(-T/T*) B^-alpha (their eq. 2) from about 0.1 T up to 60% of the
irreversibility field. with B along the tape normal the exponential temperature
law holds up to about 50 K (from 10 to about 40 K with B in the tape
plane), alpha is 0.55 to 0.75, and T* is 20 to 30 K at 0.5 T (it varies with field and angle). this
code uses alpha = 0.7 and T* = 25 K. field angle enters through an anisotropic
effective field with gamma = 3, a fitted effective value rather than the
material's mass anisotropy. that is an assumption: real tapes with artificial
pinning have angular peaks this smooth form misses. B || c is taken as the
worst case here. that holds for the tape checked below (at 20 K and 5 T its Ic
at 0 degrees is about half its Ic at 90 degrees), but some tapes have their minimum
at an intermediate angle, so a real design needs the full angular data. the absolute scale, Ic(20 K, 5 T, B || c) = 700 A per 4 mm
of width at 1 uV/cm, is an illustrative value. it is about 75% of a recent
superpower high-field tape in the robinson research institute's HTS wire
critical current database (about 2,330 A/cm, or 930 A per 4 mm, at 20 K,
5 T, B || c; doi:10.6084/m9.figshare.30184966.v1), so the margins in section 2 are on the conservative side for
tape of that grade. a real study would anchor it to vendor or in-house
short-sample data, which is what section 5 is for.

## 3. quench

![quench: solver check against wilson's speed; propagation speed vs current; protected quenches at four detection thresholds; adiabatic hot spot vs time to dump for three copper thicknesses](results/quench.png)

one 12 mm tape (40 um copper, 50 um hastelloy, RRR 100) at 20 K and 6 T along
the c-axis (Ic = 1848 A, slightly harsher than the array's worst conductor).
the 1d model solves heat conduction along the tape with current sharing.
detection triggers on the resistive voltage, then the current is held for
10 ms and dumped with a 20 ms time constant.

- **solver check:** with constant properties and a step in heating, the
  propagation speed has an exact answer (wilson). the solver is within 0.76%,
  0.36%, 0.14% and 0.08% of it at 125 to 1000 cells.
- **propagation:** 15 cm/s at 40% of Ic, rising to 2.0 m/s at 90% (at 1200 A,
  about 50 cm/s). that is one to two orders of magnitude slower than the
  5 to 20 m/s typical of LTS magnets, and in line with the strong
  current-density dependence in published REBCO analyses (bonura & senatore,
  appl. phys. lett. 108, 242602, 2016). the small normal zone heats quickly
  while its resistive voltage, which is what detection sees, grows slowly.
  that is why HTS quench detection is hard.
- **protection at 1200 A:** detecting at 100 mV takes 4.7 ms and the hot spot
  peaks at 144 K. at 300 mV it reaches 211 K, and at 1 V 370 K. (the 10 mV
  case detects at once, because the initial normal zone already exceeds
  10 mV.) the 0d adiabatic estimate (no conduction, no current sharing)
  bounds every 1d result from above, as it should: 169 K for the 100 mV case.
- **copper:** with 40 um of copper the adiabatic hot spot passes 200 K after
  about 30 ms at full current. with 20 um that drops to 5 ms. with 80 um it
  stays under 200 K for the whole 100 ms shown.

limits: a single tape, with no turn-to-turn conduction, no cooling and no
magnetoresistance (at 20 K and 6 T copper magnetoresistance is large, so its
resistivity is underestimated and its conductivity overestimated in the early,
cold part of a quench). the hastelloy heat capacity is a debye-plus-electronic estimate
(about 9% below the ~427 J/kg/K datasheet value at room temperature). copper
uses the NIST OFHC fits for heat capacity (held at its 300 K value above 300 K)
and thermal conductivity (RRR 100, zero field), and a bloch-gruneisen
resistivity. wiedemann-franz, used in an earlier version, overestimates
copper's conductivity by up to about 90% near 50 K.

## 4. ac loss

![norris transport loss, halse / brandt-indenbom strip magnetization loss, and the numerical H-formulation slab converging to bean](results/ac_loss.png)

- the analytic formulas are tested against their low- and high-amplitude limits.
- **(c)** a 1d slab solved with the H-formulation and a power-law E(J), the
  same field formulation commonly used for HTS ac loss in FEM tools, moves
  toward the bean critical-state result as n grows: within 2.8% (H_m = 0.5 H_p)
  and 4.2% (H_m = 2 H_p) at n = 120. the gap that remains is the expected rate
  (flux-creep) effect, roughly (E/Ec)^(1/n). a stiff power law needed a custom
  implicit newton stepper. scipy's general-purpose stiff solver failed above
  n of about 60.
- **design estimate:** a 1%, 1 Hz ripple on every coil current at the array
  design point dissipates about **3 W at 20 K** across the roughly 1 km of
  tape. this treats each part of the winding cross-section as a thin strip in
  its own uniform ripple field (self-field only, averaged with turn-length
  weights), which is a rough estimate: the real field varies across each
  tape's width, and dc transport current (dynamic resistance) and shielding
  by neighbouring turns are left out. assuming every turn sees the peak corner
  field instead gives 23 W, a high-end figure under the same assumptions. loss scales as the fourth power of the
  ripple below about 60 mT, so how fast the currents are trimmed matters.

## 5. test-data quality checks

`scripts/qa_report.py` writes a self-contained html report
(`results/qa_report.html`) and a csv. the input is a **synthetic** campaign: 40
short samples along a spool, with nine faults injected on purpose (voltage-tap
dropout, DAQ saturation, a ramp stopped before the criterion, a damaged sample
with low n, an Ic outlier, an ohmic baseline between the taps, a non-monotonic
current ramp, a duplicate sample id, a noisy transition). no measured data is
used.

![Ic and n-value along the spool, flagged samples marked](results/qa_overview.png)

each record is fit with a linear baseline (thermal emf and any ohmic term), the
1 uV/cm criterion and a power-law n-value, then checked at the campaign level
(robust z-score on Ic, low n, duplicate ids). across six random campaigns every
injected fault is flagged and no clean record is
(`tests/test_data_qa.py`). the raw V(I) of every flagged record is plotted, so a
person can confirm each flag:

![raw V(I) traces of the flagged records](results/qa_flagged.png)

## run it

```
python -m venv .venv
pip install -e ".[test]"                      # inside the venv; or: pip install -r requirements.txt
python -m pytest                              # 34 tests, ~30 s
python scripts/validate_fields.py             # ~2.5 min (finest FEM mesh is ~100 s)
python scripts/study_array.py                 # ~1 min
python scripts/study_quench.py
python scripts/study_ac_loss.py               # after study_array.py
python scripts/qa_report.py
```

every number above is written to a json file in `results/` by the script that
makes the figure.

## what this does not do

- no 3d FEM and no coupled thermal-electrical-mechanical solve. the structural
  number is the J B r estimate, not a stress analysis.
- no screening currents (which shift the field of REBCO pancakes), no
  no-insulation coil dynamics, and no ac loss in a coupled stack of turns
  (shielding by neighbouring turns, or dynamic resistance from dc transport
  current in a ripple field).
- the 20 mm radial build holds 200 turns at a 100 um pitch, about the bare
  thickness of the tape modeled in section 3, so the winding is effectively
  uninsulated or metal-insulated. 25 to 50 um of insulation or a steel
  co-wind per turn would lower J_e, the field and the hoop stress at the same
  current.
- the Ic surface is a published scaling with assumed parameters, not a fit to
  one product.
- planar coils on a flat plate, not on a curved winding surface.
