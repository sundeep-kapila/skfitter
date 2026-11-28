# SKFitter manual

## Commands

```text
skfitter info       CONFIG [--params]                 DFT data, crystal, neighbour shells, model size
skfitter character  CONFIG [--k K] [--bands fit|i-j]  orbital character of DFT bands at one k-point
skfitter character  CONFIG --suggest [--cutoff W]     orbital families the model lacks, over all k-points
skfitter check      CONFIG [--tolerance MEV]          the published parameters (start_from) on the DFT bands, no fit;
                                                      compares with reference/<name>_report.json (exit 1 if they differ)
skfitter fit        CONFIG [--workers N]              fit the model
skfitter bands      CONFIG                            bands of the saved fit (no refit)
skfitter berry      CONFIG [--only TYPE ...] [--index N ...] [--workers N]  the [[property]] calculations on the saved fit
skfitter run        CONFIG                            fit, then every [[property]]
skfitter export     CONFIG [--mesh auto|N|N N N] [--tol MEV] [--absolute] [--max-mb MB] [--format npz hr tb]
                                                      the saved fit as a Wannier90 model, with a band check
skfitter confidence CONFIG [--window EV]            checks that decide how far the fit's AHC/SHC can be trusted
skfitter wbcheck    CONFIG [--nk N] [--emin E --emax E --ne N] [--shc z:xy ...] [--workers N]
                                                      AHC (and SHC) from SKFitter and from WannierBerri, with timings
skfitter params                                       the bundled parameter sets
```

`-v` prints the fitter's log. `python -m skfitter` is the same command. The exit status is 0 on success, 2 for an
error in the configuration and 1 for a failed calculation.

Ctrl+C during `skfitter fit` stops the fit at the next band evaluation (with `--workers`, after the current
Jacobian) and saves the best parameters found so far, with the bands and the report as usual; the report is marked
`"stopped": true`. A second Ctrl+C aborts at once without saving.

`export` writes `<name>_hr.npz` (compressed: R, H(R), lattice, orbital centres), the Wannier90 files
`<name>_hr.dat` and `<name>_tb.dat` (H(R) and the position matrix, diagonal at R = 0: the orbital centres) and
`<name>_centres.xyz`, then reads the written model back and compares its bands with SKFitter's on the DFT path, on
the `[dft.extra]` k-points and on 200 random k-points, and both with the DFT bands on the path
(`<name>_wannier_check.json`, `<name>_wannier_bands.png`: bands and the largest difference along the path).
Conventions: H(k) = Σ_R e^{ik·R} H(R) with lattice vectors R (Wannier90's periodic gauge; SKFitter's orbital-centre
gauge differs by the phases e^{ik·c}, which a Berry-phase code recovers from the centres); energies relative to E_F
(`--absolute` adds E_F); basis site by site, each site's orbitals spin up, then spin down.
An orthogonal model is written exactly (its fitted on-site and hopping blocks; the check gives ~1e-11 meV). A
non-orthogonal model is written as its Löwdin-orthogonalised H, which has an infinite range: it is sampled on a
k-mesh, Fourier transformed and every element put on its nearest image (Wannier90's `use_ws_distance`); `--mesh
auto` (default) raises the mesh (12, 16, 20, ...) until the bands within 1 eV of E_F agree to `--tol` (RMS, meV).
Along a lattice direction the model does not hop in (a 2D layer's vacuum direction, a slab, a chain's transverse
directions) the mesh is 1: H(R) has no component there, so sampling it would only cost time. A mesh given with
`--mesh` is reduced the same way, with a note (hBN monolayer: `--mesh 6` -> 6×6×1, "the model has no hopping along
a3"); the summary line and `<name>_wannier_check.json` (`mesh_note`) say so. PRAYOGA's export uses the same rule.
The range grows as S(k) approaches singular: Mn3Ir (smallest eigenvalue of S 0.15) needs 16×16×16 for 0.3 meV,
with ~4300 R blocks, so its text files would be ~1 GB and are skipped above `--max-mb` (500); the `.npz` holds the
same model.

`confidence` checks the saved fit where Berry-phase responses are decided, which a band RMSE on the k-path does
not show (Mn3Ir: fits of similar path error gave anomalous Hall conductivities from −40 to −580 S/cm). Within
`--window` (default 0.5 eV) of E_F:

| Metric | What it compares | Grade (provisional) |
| --- | --- | --- |
| M1 | band RMSE at off-path DFT k-points the fit did not use (`[dft.extra]`: all of them for a fit made without them, else the held-out ones) (its ratio to the path RMSE is reported, not graded) | ≤ 60 meV; amber ≤ 100 meV |
| M2 | gaps between neighbouring bands (5–500 meV): RMS, median relative error, and model/DFT ratio of the 5–50 meV gaps (graded when there are ≥ 10) on the path and the unseen points; a pair the model keeps degenerate (< 0.5 meV, Kramers or P·T) with a DFT gap below 10 meV is a doublet split by an unsymmetrised DFT run and is left out | median ≤ 15% and ratio within 1.5×; amber ≤ 30%, 2× |
| M3 | orbital character of each state: weights on the model's (element, l) families from the model's Löwdin eigenvector and from the DFT projections (`[dft] projwfc`, `[dft.extra] projwfc`), total-variation distance (0 same, 1 nothing in common); families without a projection state in the pseudopotential are left out, and states with < 50% weight on the model's families go to M4 | median ≤ 0.10; amber ≤ 0.20 |
| M4 | DFT weight on projected families the model lacks (graded); weight on no projected orbital (reported) | ≤ 3%; amber ≤ 8% |
| M7 | non-orthogonal models: smallest eigenvalue of S(k) (path, random k) and the largest coupling of the Löwdin H beyond the SK neighbour range (12³ mesh) | S ≥ 0.3 and ≤ 10 meV; amber S ≥ 0.1, ≤ 50 meV |

The overall verdict is the worst of M1–M3; M4 and M7 are flagged. Calibration (path data): the Fe and Pt models of
the SKFitter paper, whose AHC and SHC are within 16% and 5% of first-principles values, are green on M2–M4 (gap median
error 9% and 5%; Fe small-gap ratio 0.85 over 39 gaps; character median 0.00 and 0.01); the Mn3Ir models, whose AHC
is about 2× off, are red on M2 (median 23–35%, small gaps 2.7–3.4× too large). M3 separates less sharply for
one-element crystals (few channels). M1 was checked on off-path grids (Fe 10³, Pt 16³): the unseen RMSE near E_F
is 38 and 49 meV, about 3× the path RMSE for both, so only the absolute value is graded. Output: the summary and `<name>_confidence.json`
(all numbers, the channels that are off on average, the states with the most different character). A fit made with
`[dft.extra]` records its held-out k-points in `<name>_settings.json`; M1 uses exactly those.

`wbcheck` is an independent check of SKFitter's Berry-phase code. It writes the model as in `export` (`.npz` only)
and computes the anomalous Hall conductivity (all three components) and the requested spin Hall components with
SKFitter and with [WannierBerri](https://wannier-berri.org), on the same Γ-centred k-mesh and Fermi energies, at
T = 0 and without adaptive refinement, so that both evaluate the same Fermi-sea sum: an orthogonal model must agree
to round-off (Mn3Ir, 20³: 5e-5 S/cm), a non-orthogonal one to the accuracy of its sampled Löwdin H(R) (`--tol`). The
spin current is the symmetrised {σ, v}/2 of the tight-binding basis in both (WannierBerri's `simple` spin current).
Output: a table at E_F, the wall times, `<name>_wbcheck.json` (all Fermi energies) and `<name>_wbcheck.png`.
The Fermi energies are `--ne` points from `--emin` to `--emax` with E_F = 0 added. WannierBerri's T = 0 calculators
take them as evenly spaced, which they are not when 0 is not one of the points (an even `--ne` on a symmetric range,
or an asymmetric range): both codes then run on the coarsest even grid that holds every asked energy (`--ne 12` on
−0.3…0.3: 23 points) and the asked energies are compared (`efermi_grid` in the JSON gives the grid's size); energies
with no common spacing within 200001 points are refused with a hint.
WannierBerri (GPL-2.0, release 26 or later) is not part of SKFitter: install it yourself (`pip install wannierberri numba`; release 26.10 needs numba but does not install it;
or `pip install skfitter[wannierberri]`). SKFitter never imports it; it runs the separate program
`skfitter/external/wb_bridge.py` (GPL-2.0-or-later) in its own process and reads the JSON it writes. Both codes run
on one core unless `--workers` is given for SKFitter.

`--k` takes a label of the DFT path (`Γ` or `G`, `K`, `M`, ...) or three fractional coordinates (`"0.5 0 0"`); the
orbital projections exist on the DFT path only, so the nearest path point is used. `--bands fit` (default) shows the
bands of the fitting window.

`--suggest` ranks the orbital families (per element: s, p, d, f) that the model does not have, from the DFT
projections of the fitted bands at every k-point of the path (degenerate states averaged; each state weighted
1 + (fermi_weight − 1) exp(−(E/fermi_window)²) as in the fit). For each family it prints

* **absolute**: its largest weight in any state of the window;
* **weighted**: the largest, over the bands of the window, of its weighted average over k;
* **average** and **missing**: its weighted average over all states, and its share of the weight that the model's
  own orbitals cannot carry (what adding it would explain);
* **centre**: its projection-weighted energy (from E_F; deep semicore states left out), a starting on-site energy;
* **electrons**, **filled**: its occupied weight per cell and that as a share of the family's capacity 2(2l+1) per
  site. A nearly full family (such as Bi 6s) adds 2(2l+1) electrons per site to `[model] electrons`, a nearly empty
  one none;
* **+params**: the parameters the model gains with it;
* **symmetry groups (site)**: the finest split of a p, d or f shell into SKFitter's orbital groups that the crystal
  symmetry allows on all sites of the element (in the structure's Cartesian axes), the number of on-site terms the
  site symmetry still allows inside the shell (`+n on-site`: a crystal field within a group or a mixing between
  groups, added with `onsite_mixing`), and the site point group. For Mn3Ir (L1₂): Mn d → `d_t2g d_eg +2 on-site
  (4/mmm)`; the t2g/eg groups and the two on-site terms together give the tetragonal (D4h) splitting about each
  Mn site's own axis. Ir d → `d_t2g d_eg (m-3m)`.

A family is suggested by a method when its value reaches `--cutoff` (0.1). The command prints the
`orbitals = { ... }` line of the model with each method's suggestions added, to paste into `[model]`, and writes
`<name>_orbital_suggestions.json`. It also prints the model's orbitals with every whole shell split as the
symmetry allows (and the `onsite_mixing` line when on-site terms remain). Nothing in the configuration is changed. Projections never add up to 1: the
weight on no atomic orbital ("projection spilling") is printed too. Part of it is plane-wave character no atomic
orbital carries, but part can belong to a valence shell the pseudopotential has no wavefunction for, so projwfc.x
cannot project on it (Mn 4p and Ir 6p in Mn3Ir). The command lists such shells (`valence shells without a
projection`: p at the outermost s shell, d one shell lower for transition metals and lanthanides / actinides, f two
lower for lanthanides / actinides) and, when the unassigned weight is at least 3% per state and at least half of
what the model cannot carry, prints a note that names them as candidates (Mn3Ir with s and d: 10% per state, "try
adding Ir p, Mn p"). Their share cannot be ranked from the projections; a fit with them added is the test. The
shells are read from the projection file's state labels (QE); VASP PROCAR files carry no such labels.

## Configuration file

A TOML file. Paths are relative to the configuration file.

### Top level

| Key | Default | Meaning |
| --- | --- | --- |
| `name` | file name | stem of every output file |
| `output` | `"out"` | output folder; it also holds the copies of the DFT inputs and a cache (`dft_cache.npz`) |

### `[dft]`

| Key | Meaning |
| --- | --- |
| `code` | `"espresso"` (default) or `"vasp"` |
| `xml` | QE: the `pw.x` XML file of the non-self-consistent bands run (required) |
| `bands_in` | QE: the input of the bands run (k-path and labels) |
| `scf` | QE: the SCF output (Fermi level, magnetic moments) |
| `projwfc` | QE: the `projwfc.x` `filproj` file (orbital projections); the spin-down file `..._down` next to an `..._up` file is read too |
| `vasprun`, `kpoints` | VASP: `vasprun.xml` (with `LORBIT = 11` for projections) and the line-mode `KPOINTS` |
| `archive` | one zip with the run's files instead of the keys above (see below) |
| `spin` | the DFT spin texture ⟨σ_x⟩, ⟨σ_y⟩, ⟨σ_z⟩ of every band and k-point (spin-orbit / non-collinear runs): QE `true` with an archive, or the `bands.x` energies file, e.g. `"qe_spin"` (its `.1 .2 .3` next to it); VASP `true` (from `vasprun.xml`'s projections) |

Files may be gzipped (`.gz`).

**A run as one zip.** `archive = "run.zip"` takes the files from a zip, found by their role: Quantum ESPRESSO's own
names (`qe_bands.xml`, `qe_bands.in`, `qe_scf.out`, `qe_projwfc_up`, the `bands.x` files `qe_spin`, `qe_spin.1/.2/.3`),
the same with a run's seed in front (`<seed>_qe_bands.xml`, as in PRAYOGA's downloads), `data-file-schema.xml`, and for
VASP `vasprun.xml` and `KPOINTS`. A zip inside the zip is searched too (PRAYOGA's `<seed>_qe_run.zip`); a file at the top
level wins over one inside. The required files (and the spin files with `spin = true`) must be there: otherwise the
error names what is missing and what the zip holds. If two files fit one role, name one: `xml = "results/a_qe_bands.xml"`
(keys next to `archive` are names inside the zip; `spin = "inner.zip/qe_spin"` names the bands.x energies file the same way). A PRAYOGA download of a run started "From this SCF" in the same project holds both runs under one prefix (the second run's files with a hash in front, e.g. `results/dc3290_<seed>_qe_bands.xml`, and two inner run zips): name that run's members. The files are unpacked once into `<output>/.dft_archive/`, and
`skfitter info` lists which members were used. `[dft.extra]` takes `archive` (and `spin`) the same way. A VASP band
run without its `KPOINTS` (as a file or in the zip) gets its line-mode path rebuilt from `vasprun.xml` (points per
segment and each segment's ends; Γ is labelled, other corners K1, K2, ...).

**Spin texture.** With `[fit] spin_weight` it is also fitted (see `[fit]`), and every fit report gives the spin agreement on the path and the off-path points (median |σ_TB − σ_DFT|, share within 90°). `skfitter info` reads it, checks it against the bands run (same k-points, same energies: bands.x
must run on the bands run with `lsym = .false.` and `no_overlap = .true.`) and reports its size, the share of states in
degenerate pairs (two neighbouring bands within 10 meV whose spins cancel: with inversion and time reversal, or P·T in an
antiferromagnet, the spin of one state of a pair is arbitrary) and the largest |⟨σ⟩| near E_F. QE's bands.x gives the
spin of the whole state; VASP's projections give it per ion as well (⟨σ⟩ = Σ m / Σ weight over the PAW spheres, so its
length is an estimate). A collinear VASP run has no texture (its spin is up / down along SAXIS) and is refused.

#### `[dft.extra]`: band data off the k-path

A band fit to a k-path fixes the model only along that path. Responses that integrate over the whole Brillouin zone
(anomalous and spin Hall conductivities) also depend on the bands elsewhere. A second QE `calculation = 'bands'`
run from the same SCF at a list of k-points (e.g. the points of a uniform grid that are distinct by symmetry and
not on the path, written as a `crystal_b` list with 1 point per node) can be fitted together with the path:

| Key | Default | Meaning |
| --- | --- | --- |
| `xml` | – | the `pw.x` XML of that run (same `nbnd` as the path run; its E_F should equal the path's) |
| `weight` | 1 | weight of these k-points relative to the path (the `fermi_weight` and `gap_weight` terms apply to them too) |
| `holdout` | 0 | fraction of the points (random) left out of the fit and only reported, as a test of the model away from the fitted data |
| `seed` | 0 | the random choice of the held-out points |
| `projwfc` | none | the `projwfc.x` file of that run: orbital character off the path for `skfitter confidence` (M3, M4) |
| `archive`, `spin` | none | the run's files from one zip, and its bands.x spin texture, as in `[dft]` |

The k-points are not part of the k-path: they get no symmetry-point weight and are not in the band plots, and the
reported RMSE is still the path's. The fit report adds `extra_kpoints` (RMSE, RMSE within 1 eV of E_F and gap errors
near E_F, for the fitted and the held-out points). Quantum ESPRESSO only; not yet combined with `model_states_only`
or `scissor`.

### `[model]`

| Key | Default | Meaning |
| --- | --- | --- |
| `orbitals` | required | orbitals per element, e.g. `{ Fe = ["s", "p", "d_t2g", "d_eg"] }` |
| `magnetic_orbitals` | `{}` | orbital groups with an exchange splitting Δ, e.g. `{ Fe = ["d_t2g", "d_eg"] }` |
| `bands_below`, `bands_above` | 4, 4 | DFT bands fitted below / above the Fermi level (per spin with SOC) |
| `neighbours` | 3 | number of neighbour shells of the cell (sets the bond cutoff: shell N + 0.1 Å) |
| `hopping` | `"decay"` | `"decay"`: V(r) = V₀ (d₀/r)^η per element pair (d₀ = the pair's nearest bond); `"shell"`: an independent integral per shell of each element pair |
| `soc` | `false` | on-site spin–orbit coupling λ per element and orbital family. Needs DFT bands with spin-orbit coupling (a non-collinear run): on a run without it whose up and down bands are the same (non-spin-polarised, or a compensated magnet) SKFitter stops with "spin-orbit needs a DFT run with spin-orbit (noncollinear); this run has none"; on a collinear magnet with different up and down bands it fits but warns that λ is not determined by the data |
| `soc_orbitals` | all | the p, d, f families that carry λ when `soc = true`, e.g. `{ Bi = ["p"], Eu = ["d"] }` (Eu 4f left out, as for a scalar-relativistic pseudopotential); elements not listed get none. Symmetry subshells of the orbital set may be named instead of (or next to) a family to give each block of L·S its own λ: `{ Ir = ["d_t2g", "d_eg"] }` fits λ inside t2g and λ between t2g and e_g (L has no matrix elements inside e_g); `{ Mn = ["pxy", "pz"] }` fits λ inside pxy and between pxy and pz (the λ‖ / λ⊥ of an axial site). A family next to one of its subshells covers the other blocks. A listed subshell also gets the blocks that couple it to the family's other subshells, listed or not: `{ Ni = ["d_e1"] }` fits λ inside d_e1 and between d_e1 and dz2 and between d_e1 and d_e2. These blocks stay because they are part of that subshell's own spin-orbit coupling - L couples m = ±1 to m = 0 and ±2, and inside dz2 or e_g it vanishes, so for such a subshell the coupling to the others is all its spin-orbit coupling there is; dropping them would leave a ticked dz2 or e_g without any. Equal block λ give exactly the one-λ model, and `start_from` a one-λ fit starts every block at the family's λ |
| `overlap` | `false` | non-orthogonal model with fitted overlap integrals |
| `electrons` | from DFT | number of electrons in the model (sets the Fermi level of the model) |
| `fit_eta` | `true` | fit the decay exponents η (decay law; for shells, the scaling of bonds off their shell distance) |
| `eta` | 2.5 | fixed η when `fit_eta = false` |
| `symprec` | 0.001 | symmetry tolerance (Å) for space group, equivalent sites and orbital groups |
| `model_states_only` | `false` | fit only the DFT states with at least half their weight on the model's orbitals (needs the projections; non-magnetic, non-collinear and collinear magnetic data); the window is rebuilt from those states at every k-point |
| `scissor` | 0 | shift of the DFT conduction bands (eV) before the fit |
| `onsite_mixing` | none | `true` or a list of elements: on-site couplings between groups allowed by the site symmetry |
| `site_classes` | `"structure"` | how sites are grouped into classes (one on-site energy per class): `"structure"` from the crystal alone (as before 1.1.1); `"magnetic"` from the magnetic space group with the site moments, so that sites with different moment sizes, or the unequal sublattices of a ferrimagnet, get their own classes (see below) |
| `exchange` | `"global"` | `"global"`: one exchange splitting `delta_spin_<El>_<x>` for every site of the element; `"class"`: one per site class, `delta_spin_orbit<n>_<El>_<x>`; `"stoner"`: Δ of a class = `I_<El>_<x>` × \|m_class\| (see below) |
| `stoner_orbitals` | all | with `exchange = "stoner"`: the families / subshells of `magnetic_orbitals` that follow I × \|m\|, e.g. `{ Ni = ["d_t2g", "d_eg"] }`; the others keep one global `delta_spin_<El>_<x>` |
| `moment_tol` | 0.05 | moments (μB) closer than this count as equal when sites are classed (`site_classes = "magnetic"`) |
| `site_moments` | from DFT | the moment (μB) of every DFT site for `site_classes = "magnetic"` (default: the pw.x SCF output, last "Magnetic moment per site" block; VASP: OUTCAR next to vasprun.xml, else MAGMOM) |
| `extra_sites` | none | basis sites that are not atoms of the DFT run, `{ X = [[f1, f2, f3], ...] }` (fractional coordinates of the DFT cell): e.g. an orbital centred in each oxygen vacancy of a supercell, for electrons trapped in the vacancy (as empty spheres in LMTO, the floating basis functions of F centres or the interstitial quasi-atoms of electrides). Give their orbitals under `orbitals` (`X = ["s"]`). They bring no electrons and no moment; they get their own on-site energies (`e_orbit<n>_X_s`, one per symmetry class) and integrals (`v_X_s-Ni_deg_sds_0`, `v_Ni_s-X_s_sss_0`, `v_X_s-X_s_sss_0`, ...). The label must not be an element symbol; `X` by convention. Add their states to `bands_above` when the window covers every state of the model |

Extra sites, for example one s orbital in each of two oxygen vacancies of a NiO supercell (the label `X` and the
fractional positions are the user's choice; the vacancy sites are those of the removed O atoms):

```toml
[model]
orbitals = { Ni = ["d", "s"], O = ["p"], X = ["s"] }
extra_sites = { X = [[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]] }
bands_above = 2              # the two vacancy states, when the window would otherwise end at the atoms' states
```

`skfitter info` lists the extra sites with the atoms (and their shells: `v_Ni_s-X_s_sss_0`, ...). They have no DFT
projections: `skfitter character --suggest` leaves their orbitals out of the ranking (their weight is part of the
unassigned weight), keeps them in the suggested `orbitals` line and lists them as `extra sites`.

#### Magnetic site classes and the exchange per class

By default the classes of equivalent sites come from the crystal structure alone (pymatgen / spglib without moments),
and every site of a magnetic element has the same exchange splitting Δ (with the sign of its moment). That is right
for a ferromagnet and for an antiferromagnet whose up and down sites are equivalent, but not for a ferrimagnet or a
defect cell in which the moments differ from site to site. `site_classes = "magnetic"` classes the sites with the
operations of the magnetic space group (spglib, the collinear site moments): a plain operation joins two sites with
the same moment, an operation combined with time reversal two sites with opposite moments. So the up and down
partners of an antiferromagnet stay one class (one on-site energy, Δ with opposite signs), while sites with different
moment sizes, or sublattices that no operation relates, become classes of their own. Moments are compared to
`moment_tol` (0.05 μB), so numerical noise does not split classes. Extra sites carry no moment. `exchange = "class"`
then gives every class its own Δ: `delta_spin_orbit<n>_<El>_<x>` (n = the class, as in `e_orbit<n>`; x = the family
or subshell of `magnetic_orbitals`). Values given for the global names (`delta_spin_Ni_d_eg`) in `start_from`,
`[fit.initial]`, `[fit.bounds]` and `[fit.fix]` apply to every class; a class split off by the moments starts at the
values of the class it came from (`e_orbit24_*` from `e_orbit8_*`), so the first evaluation reproduces the
moment-blind fit exactly. A spin-polarised run whose up and down bands coincide (a compensated antiferromagnet) is
fitted with a magnetic model (both channels, with exchange) when `site_classes = "magnetic"`; before, such data gave
a non-magnetic model. `skfitter info` and `character --suggest` list the classes with their moments; the fit file's
settings record `site_classes`, `exchange` and the class map, and a fit made with other settings is not loaded.
The orbitals of a site may be listed in any order: a fit loads into a model with the same orbitals in another order
(the parameter names do not depend on it; on-site mixing matrices saved by basis position are permuted).
`skfitter info` reports a compensated run (equal up and down bands, site moments of at least 0.5 μB) as e.g.
"magnetic: compensated (site moments ±1.61–1.68 μB, net 0.00)" (`workflow.magnetic_from_moments`); its band window
counts both spins when the model is magnetic (site_classes = "magnetic" with magnetic_orbitals).

Example, NiO with 18.75% O vacancies (2×2×2 conventional AFM-II supercell, PBE+U): the cell is ferrimagnetic
(0.47 μB per cell). The four Ni at 9–12 carry +1.22 μB and the four at 25–28 −1.06 μB, but the structure alone puts
them in one class with one Δ, so every model level near E_F is an exact up/down pair while the DFT levels are
single (gap errors 100%). With

```toml
[model]
orbitals = { Ni = ["s", "d_t2g", "d_eg", "p"], O = ["p"], X = ["s"] }
magnetic_orbitals = { Ni = ["s", "d_t2g", "d_eg"] }
extra_sites = { X = [[0.25, 0.0, 0.0], [0.75, 0.5, 0.5], [0.25, 0.5, 0.5], [0.75, 0.0, 0.5], [0.25, 0.0, 0.5], [0.75, 0.5, 0.0]] }
site_classes = "magnetic"
exchange = "class"

[fit]
start_from = "out_vac19_u_xp/nio_vac19_u_xp_fit.json"    # a moment-blind fit: global delta_spin_* fill every class
```

`skfitter info` lists 24 classes instead of 12 (`Ni orbit8: sites 9-12 (+1.22 μB)`, `Ni orbit24: sites 25-28
(-1.06 μB) (split from orbit8)`; no operation with time reversal, so the up and down sublattices separate) and 36
exchange parameters. In the compensated 3% V_O cell the up and down sites stay paired in every class; the AFM-II
order along [111] lowers the vacancy's cubic site symmetry, so a few classes of the structure split (e.g. the two Ni
on the [111] axis through the vacancy from the six other second neighbours).

#### Stoner-tied exchange

With `exchange = "class"` every class gets a free Δ, and in a cell with many classes the free Δ need not follow the
moments (in NiO with 19% V_O the fitted Δ_eg correlate with |m| at −0.13: on-site energies and Δ trade off).
`exchange = "stoner"` ties them to the DFT moments: Δ_c,x = I_x × |m_c|, with |m_c| the mean DFT moment of class c
(the moments of `site_classes = "magnetic"`; extra sites none) and the sign of the site's moment, and one Stoner
parameter I_<El>_<x> (eV/μB) per family or subshell of `magnetic_orbitals`. A family can keep one global Δ instead
(`stoner_orbitals`), e.g. Ni s with a small, fixed Δ_s. The per-class Δ are written to the fit file (as
`delta_spin_orbit<n>_<El>_<x>`), and `info` (at the starting values), `fit` and `check` print them with |m_c|.

Starting values: from a fit with one global Δ, I = Δ / |m_ref| with m_ref the element's largest class moment (the
bulk-like sites); from a fit with a Δ per class, the least-squares ratio over its classes, I = Σ Δ_c |m_c| / Σ |m_c|²;
a family kept global starts at the mean of the class values. Bounds and fixed values are given for the I names
(`I_Ni_d_eg = [2, 8]`); global Δ names of Stoner families are refused with the names to use.

Example, NiO with 18.75% O vacancies (moments 1.06–1.69 μB, the classes of `site_classes = "magnetic"`):

```toml
[model]
magnetic_orbitals = { Ni = ["s", "d_t2g", "d_eg"] }
site_classes = "magnetic"
exchange = "stoner"
stoner_orbitals = { Ni = ["d_t2g", "d_eg"] }        # Ni s: one global Δ_s

[fit]
start_from = "out_vac19_u_stoner/nio_vac19_u_stoner_fit.json"   # Δ per class fixed at 8.420 |m|/1.681 (e_g) ...

[fit.bounds]
I_Ni_d_eg = [2.0, 8.0]
I_Ni_d_t2g = [-0.5, 2.0]

[fit.fix]
delta_spin_Ni_s = -0.35011857
```

The start gives I_eg = 5.009 and I_t2g = 0.811 eV/μB (the pristine ratios 8.420/1.681 and 1.364/1.681) and
reproduces the fixed-Δ fit (118.3 meV) with 2 exchange parameters instead of 24; `skfitter info` lists
`Ni orbit24 (sites 25-28): |m| 1.058 μB, Δ_s -0.350, Δ_d_t2g +0.859, Δ_d_eg +5.301 eV`.

`skfitter info` and `character --suggest` also give advice from the DFT site moments (nothing is changed): (a) a net
moment, or up / down sites with |m| that no site of the other spin has, means that moment-blind classes force
spin-degenerate levels - use `site_classes = "magnetic"`; (b) one element's |m| spread over more than 0.05 μB means
that `exchange = "class"` or `"stoner"` lets those sites carry their own splitting. The moments behind each advice
are listed.

Orbital names: `s`, `s*`, `p`, `px`/`py`/`pz`, `pxy`, `d`, `d_t2g`/`d_eg`, `dz2`/`d_e1`/`d_e2`, `f`, `f_a2u`/`f_t1u`/`f_t2u`
and the other f groups. A split must be allowed by the site symmetry; SKFitter checks it and says which groups mix.

#### Parameter names

Every two-centre integral belongs to one pair of (element, orbital group) and is named

    v_<El1>_<orbital1>-<El2>_<orbital2>_<integral>_<shell>

for example `v_Mn_d-Mn_d_dds_0`, `v_Ir_d-Mn_d_ddp_1`, `v_Ir_s-Mn_d_sds_0` or, between symmetry groups,
`v_Bi_pz-Mn_dz2_pds_0` (group names without underscores: `d_t2g` → `dt2g`). The pair is written with the lower
l first, then in element order, then by group; `<integral>` is the two families and σ, π, δ, φ (`sss`, `sps`,
`pds`, `ddd`, `ss*s`, ...). An s–p integral therefore depends on which element carries the s orbital
(`v_Ir_s-Mn_p_sps` and `v_Mn_s-Ir_p_sps` are different integrals). The suffix counts the neighbour shells of that
element pair: `_0` is the pair's nearest bond, `_1` its next distance, and so on (`skfitter info` lists the shells
of every pair). With `hopping = "decay"`, `_0` is V₀ at the pair's nearest bond d₀ and
`eta_<El1>_<orbital1>-<El2>_<orbital2>_<integral>` its exponent. Overlaps are `s_...` and `eta_s_...`. On-site
energies are `e_orbit<n>_<El>_<orbital>` (n = the equivalence class of the site), spin–orbit couplings
`lambda_<El>_<family>`, or per subshell block `lambda_<El>_<orbital>` (inside one group, e.g. `lambda_Ir_d_t2g`) and
`lambda_<El>_<orbital1>_<orbital2>` (between two, names sorted, e.g. `lambda_Ir_d_eg_d_t2g`), and exchange splittings `delta_spin_<El>_<orbital>`, or per site class `delta_spin_orbit<n>_<El>_<orbital>`
(`exchange = "class"`), and Stoner parameters `I_<El>_<orbital>` (eV/μB, `exchange = "stoner"`).

Fits saved before version 1.0.0rc5 used one integral per orbital pair for all element pairs (`v_dds_0`,
`v_pz.dz2.s_1`, shells counted over the whole cell). `start_from`, `skfitter check` and model files read them and
rename the integrals for the element pairs with the same bands.

### `[fit]`

| Key | Default | Meaning |
| --- | --- | --- |
| `method` | `"ls"` | `"ls"` bounded least squares (multi-start), `"de"` differential evolution |
| `starts` | 8 | random starts of the least-squares fit |
| `workers` | 1 | threads for the finite-difference Jacobian of each least-squares step (`skfitter fit --workers N`) |
| `tolerance` | 1e-10 | relative change of the loss (and of the parameters) at which a least-squares start stops; a looser value such as 1e-6 ends long fits much earlier - compare its result with the default before relying on it |
| `overlap_floor` | 0.05 | non-orthogonal models: the smallest eigenvalue the overlap matrix S(k) may take at the fitted k-points; below it a penalty is added. A nearly singular S sends states to very high energies, which a fit can exploit to drop unwanted states from the fitted window at a few k-points (an unphysical model; `skfitter berry` then fails with 'not positive definite'). The fit reports the smallest eigenvalue on the fitted k-points and on random k-points of the zone; 0 switches the penalty off |
| `seed` | 0 | random seed |
| `refine_max_nfev` | 300 | iterations of the final least-squares refinement (each needs a Jacobian, i.e. one band evaluation per parameter, which is not counted: 300 iterations of a 400-parameter model are ~120 000 band evaluations; use `tolerance` to stop on a plateau) |
| `maxiter`, `popsize` | 200, 15 | differential evolution |
| `k_stride` | 1 | use every n-th k-point |
| `fermi_weight`, `fermi_window` | 1, 0.5 | weight w_F of bands near E_F: w = 1 + (w_F − 1) exp(−(E/ε_F)²) |
| `symmetry_weight`, `symmetry_width` | 1, 2 | weight w_S at the high-symmetry points (and that many neighbours) |
| `gap_weight` | 0 (off) | adds a residual for the gap ΔE = E₍ₙ₊₁₎ − Eₙ between every pair of neighbouring fitted bands near E_F: √w_G · exp(−(E_mid/ε_G)²) · Δ₀/(ΔE_DFT + Δ₀) · (ΔE_TB − ΔE_DFT). The Berry curvature goes as 1/ΔE², so the anomalous and spin Hall conductivities depend on the small spin–orbit and exchange gaps near E_F, which a fit of absolute energies (`fermi_weight`) does not target: a common shift of two bands costs as much as a wrong splitting. Gaps well below Δ₀ count with their absolute error, larger ones with Δ₀ times their relative error. Together with `fermi_weight = 10` the gap residuals need `gap_weight` ≈ 100–1000 to carry a noticeable share of the fit (Mn3Ir: 2% of the loss at 10, 16% at 100, 66% at 1000) |
| `gap_scale`, `gap_window` | 0.05, 0.5 | Δ₀ and ε_G above (eV); E_mid is the pair's mean DFT energy relative to E_F |
| `gap_min`, `gap_max` | 0.005, 0.5 | only pairs with gap_min ≤ ΔE_DFT ≤ gap_max (eV) are used; gap_min leaves out symmetry doublets (Kramers or P·T pairs) that an unsymmetrised DFT run splits by a few meV |
| `spin_weight` | 0 (off) | needs `[dft] spin` (and optionally `[dft.extra] spin`): adds s · √w_S · (σ_TB − σ_DFT) for the x, y and z spin of every state within `spin_window` of E_F that is not in a degenerate pair (DFT pairs as marked by the spin reader; model states closer than ~2 meV to a neighbour fade out smoothly), on the path and the fitted off-path points. Bands are matched by index as for the energies. The spin of a non-orthogonal model is ⟨c\|σ⊗S₀\|c⟩ with its generalised eigenvectors. Energies fix the bands but not their spin character, which the spin Hall conductivity depends on (Mn3Ir: six fits of equal band quality point the spin within 90° of DFT for only 50–57% of the off-path states, and their SHC differs in sign). With `fermi_weight = 10` and `gap_weight = 1000`, `spin_weight` ≈ 10–30 gives the spin a noticeable share of the fit |
| `spin_window`, `spin_scale` | 0.5, 0.1 | the window around E_F (eV) and s (eV): with weight 1, a fully wrong spin (Δσ = 1) costs like a 100 meV band error |
| `start_set` | `"harrison"` | starting values and bounds: a bundled set (`skfitter params`) or `"default"` |
| `start_from` | none | a `*_fit.json` / `*_fit.txt` of an earlier fit (a warm start; a decay-law fit can start a shell model, a whole-shell fit a split model). Its values take precedence over `[fit.initial]`, which then only starts the parameters the earlier fit lacks (a note lists any it ignores); `[fit.bounds]` are widened to include the start values; `[fit.fix]` still fixes |
| `[fit.initial]` | | starting values, `key = value` |
| `[fit.bounds]` | | bounds, `key = [low, high]` |
| `[fit.fix]` | | fixed parameters, `key = value` |

`skfitter info CONFIG --params` lists the parameter names with their starting values and bounds.

The default bounds of the exchange splittings `delta_spin_*` are ±5 eV, enough for Fe (Δ ≈ 2–3 eV) but not for
large moments: set them in `[fit.bounds]`, as the MnTe and EuMn₂Bi₂ examples do (Mn 3d 3–12 eV, Eu 4f 8–12 eV).
A fit warns about every parameter that ends at a bound.

The loss is L = (1/N) Σ w_nk (E^TB_nk − E^DFT_nk)², with the weights above.

### `[[property]]`

One table per calculation; `type` selects it. The keys and defaults:

| `type` | Keys (defaults) |
| --- | --- |
| `berry_path` | `component` (`"z"`), `dk` (0.01 Å⁻¹) |
| `berry_map` | `component`, `nk` (60), `k3` (0, fractional third coordinate) |
| `wilson` | `wn` (120 points per loop), `wnr` (30 radii), `wr` (0: automatic radius), `k3` |
| `chern` | `nk` (60), `k3` |
| `wcc` | `fixed` (`"k3"`), `fixed_value` (0), `loop` (`"k2"`), `n_loop` (60), `n_scan` (41), `full` (true), `n_occupied` (0: the bands below E_F) |
| `spin_berry_path` | `spin`, `alpha`, `beta` (`"z"`, `"x"`, `"y"`), `dk`, `efermi` (0), `smearing` (0), `units` (`"au"`) |
| `ahc` | `component`, `nk` ([40, 40, 40]), `emin`, `emax` (−1, 1 eV), `num_efermi` (201), `smearing` (0.01 eV), `refine` (true), `refine_window` (0: all bands), `bands` (`"all"` or `"fitted"`) |
| `shc` | `spin`, `alpha`, `beta` (`"z"`, `"x"`, `"y"`; or Cartesian vectors such as `[1, 1, 1]`), `nk`, `emin`, `emax`, `num_efermi`, `smearing`, `refine`, `refine_window` |
| `shc_temperature` | `spin`, `alpha`, `beta`, `nk` ([30, 30, 30]), `temperatures` ([0, 100, 200, 300] K), `efermi`, `n_shifts` (4), `refine` |

The conductivities sum over a uniform k-mesh and then refine, up to three times, the cells where a band's Berry
curvature is large (near band crossings), each into 4³ smaller cells. In a metal with many bands near each other
(magnetic, with SOC) most cells can qualify and the refinement then dominates the time; `refine_window = W` (eV)
lets only the bands within W of the scanned Fermi energies decide (a pair of occupied bands cancels in the sum),
which in Fe changes the AHC by about 2 % at a fraction of the cost. `skfitter berry --workers N` evaluates the
k-points on N threads (set `OMP_NUM_THREADS=1`), and prints the progress of the uniform mesh and of each
refinement level with the time left.

The spin Hall conductivity σ^spin_αβ is the spin current along `alpha`, polarised along `spin`, for a field along
`beta`. Each may be a Cartesian vector (normalised internally), which gives any component in a rotated frame; for
example spin = [1, 1, 1], alpha = [1, −1, 0], beta = [1, 1, −2] is σ^z_xy in a frame with z normal to a (111) plane.
The output files are then named `..._shc_s111_a1-10_b11-2`.

SKFitter's properties are the electronic and Berry-phase ones above. Transport (Boltzmann transport against μ or
doping, hopping transport between localised states) is not part of SKFitter: write the saved fit out as a model
(`skfitter export` for Wannier90 files, or `SKModel.from_fitter(fitter).save(path)` for the model file
`<seed>_model.json`) and run it in PRAYOGA Properties (`boltzmann.transport`, `boltzmann.hopping`), which take SK
fits, extra sites included, and Wannier models alike. `[transport]` and `[hopping]` tables in a configuration
(written for the development versions) are ignored.

Wilson loops and Chern numbers are for two-dimensional hexagonal zones (valleys K and K′). Conductivities are in
S/cm ((ħ/e) S/cm for the spin Hall conductivity).

`wcc` gives the hybrid Wannier charge centres of the occupied bands on a plane of the zone: the reduced coordinate
`fixed` is held at `fixed_value`, Wilson loops run along `loop`, and the third coordinate is scanned from 0 to 1
(`full = true`) or to 1/2. The centres are fractions of the real lattice vector along `loop`. From them come the
Chern number of the plane (winding of the summed centres, full scan) and its Z2 index (Soluyanov-Vanderbilt
largest-gap method over half the plane, cross-checked with fixed reference lines). Z2 needs time-reversal symmetry;
for a 3D insulator the strong index is (Z2(k3 = 0) + Z2(k3 = 1/2)) mod 2, from two `wcc` entries. The occupied bands
must be separated from the rest on the whole plane (a metal needs `n_occupied`).

## Output files

See the README. The `.dat` files are plain text with a header line naming the columns.

## Using SKFitter from Python

What the command line shows is also available as functions of `skfitter.workflow`, for scripts and front ends
(PRAYOGA's web app uses them):

| Function | What it returns (the CLI's output) |
| --- | --- |
| `fit_report(fitter, result, wall, name=None)` | the fit report of `fit` / `check` (`<name>_report.json`): errors, RMSE within 1 eV of E_F, parameters, those at a bound, exchange per class, stopped, gaps near E_F, off-path k-points, spin texture, smallest overlap eigenvalue |
| `suggest(cfg, dft, project_dir, opts, bands="fit", cutoff=0.1, projwfc=None, log=print)` | `character --suggest` (`<name>_orbital_suggestions.json`), plus `setup`: the band window, the model's orbitals and parameter count, the weights, the suggested `[model] orbitals` per method, the shells split by symmetry, the advice lines |
| `spin_bands(fitter, dft)` | `bands --spin`: the DFT and model bands of a collinear magnet resolved by spin (path distance, ticks, up / down arrays) |
| `confidence(fitter, dft, extra_dft=None, project_dir=None, name=None, window=0.5, erange=None, tail_mesh=None)` | `confidence` (`<name>_confidence.json`; `skfitter.confidence.summary_lines` gives the terminal summary) |

`skfitter.wannier.periodic_mesh(kernel, mesh)` and `uniform_energies(E)` are the export-mesh and Fermi-grid rules
above.

## File formats

Model files and property results carry a `format` marker: `prayog-sk-model`, `prayog-tb-model`,
`prayog-modified-model`, `prayog-continuum-model`, `prayog-property-result` (shared with PRAYOGA). Since 1.1.4 SKFitter
also reads the same markers spelled `prayoga-...`, which a later release will write; 1.1.4 still writes `prayog-...`,
so its files stay readable by older versions (`skfitter.formats`).

## Licence

Copyright (C) 2026 Indian Institute of Technology, Bombay. SKFitter is free software under the GNU Affero General
Public License, version 3 or (at your option) any later version (AGPL-3.0-or-later); the WannierBerri bridge
(`skfitter/external/wb_bridge.py`) is a separate program under GPL-2.0-or-later. The example and test data are CC BY
4.0. See the README.
