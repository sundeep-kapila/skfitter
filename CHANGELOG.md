# Changelog

## 1.1.5 (2026-12-10)

Fix for `skfitter confidence` on compensated magnets. Fits, configurations and files give the same results as 1.1.4
(the `check` numbers of the eight examples are unchanged).

- `skfitter confidence` (and `workflow.confidence`) crashed with an IndexError in `confidence.dft_states` on a
  compensated antiferromagnet modelled with both spin channels (`site_classes = "magnetic"`; e.g. NiO, NiO with
  vacancies): the DFT data keep one channel (up and down bands equal), while the fitted window indexes the
  spin-doubled band list the fit uses. New `confidence.fitter_bands` aligns the single channel with that list (band j
  of the doubled list is band j // 2) for the DFT energies and projections of M3 / M4, the finer-channel weights and
  the off-path bands of M1 / M2. Tested on a compensated MnTe-like toy and on the NiO 3 % V_O Stoner fit (186.23 meV;
  confidence now runs: M3 median 0.08).
- README (the PyPI page): the links to the manual, LICENSE, AUTHORS.md, CITATION.cff and the data licence are
  absolute GitHub links pinned to the release tag (`…/blob/v1.1.5/…`), so they open from pypi.org; a test keeps them
  absolute, pinned to `__version__` and pointing at files that exist.
- API stability test: the further SKFitter names PRAYOGA uses - `workflow.error_report`, `load_dft_espresso`,
  `sidecar_path`, `core.angular_momentum_matrices`, `check_soc_orbitals(..., family_map)`, `skfitter.spin_texture`
  (`SpinError`, `read_qe`, `check_against`, `summary`), the SKFitter methods `_prepare_fast_model`, `_model_spins`,
  `_spin_degenerate_factor`, `fit_error_report`, `_symmetry_k_indices`, the class tables `FAMILY_MAP` /
  `SUB_ORBITALS`, and the spin-band view's fast-model keys and array shapes (graphene example).

## 1.1.4 (2026-11-29)

Licence change, API for front ends, and fixes S7, S9, S10. Backward compatible: 1.1.3 fits, configurations and
files give the same results; the command line's output is unchanged apart from the notes below.

- Licence: GNU Affero General Public License v3.0 **or later** (AGPL-3.0-or-later; was AGPL-3.0-only), copyright
  Indian Institute of Technology, Bombay (approved by IIT Bombay, 28 Nov 2026). SPDX identifier and copyright line in
  every Python file (`tools/licence_headers.py --check`, tested); README licence section (commercial licence from
  IIT Bombay, contact Sundeep Kapila), new AUTHORS.md; the WannierBerri bridge stays GPL-2.0-or-later; the example
  and test data stay CC BY 4.0. LICENSE (the AGPL-3.0 text) is unchanged.
- Public report functions (S8): `workflow.fit_report`, `workflow.suggest`, `workflow.spin_bands` and
  `workflow.confidence` (+ `workflow.at_bounds`) return what `fit` / `check`, `character --suggest`, `bands --spin`
  and `confidence` show; the CLI calls them (stdout and every written file identical to 1.1.3 on the graphene, MnTe
  and iron examples). `suggest` adds a `setup` entry (window, model orbitals, weights, suggested `[model] orbitals`,
  symmetry split, advice lines). In the API stability test.
- Export mesh (S9): `wannier.default_mesh` / `auto_blocks` / `export` use 1 k-point along lattice directions the
  model does not hop in (hBN monolayer: n×n×1 instead of n×n×n; the same H(R)); a given `--mesh` is reduced with a
  note ("k-mesh 6×6×6 reduced to 6×6×1: the model has no hopping along a3."), shown by `skfitter export` and kept as
  `mesh_note` in the export info and `<name>_wannier_check.json`. New `periodic_axes`, `periodic_mesh`,
  `AUTO_MESHES`. The rule and notes are PRAYOGA's (same mesh for the same model).
- WannierBerri Fermi energies (S10): WannierBerri's T = 0 AHC / SHC take the Fermi energies as evenly spaced (26.11
  refuses others; earlier releases put the values on the wrong energies). `wannier.uniform_energies` gives the
  coarsest even grid holding every asked energy (at most 200001 points, PRAYOGA's rule); `run_wannierberri` runs the
  bridge on it and returns the asked energies (`efermi`, `efermi_grid`); `wbcheck` runs SKFitter on the same grid
  (no interpolation) and says so. Lists that were already even (the default `--ne 13`) are unchanged.
- Windows consoles (S7): the UTF-8 console set-up (since 1.0.0rc5 in `skfitter`) moved to `skfitter._console` and
  is used by `python -m skfitter.model` too; tested with cp1252 streams and a redirected subprocess.
- Format markers (issue 38, step 1): every reader accepts `prayog-...` and `prayoga-...` (sk / tb / modified /
  continuum models, property results; `skfitter.formats`); files are still written with `prayog-...`.
- `wannierberri_status` checks the import in the temporary folder (importing WannierBerri writes
  `wannierberri.out` into the current folder).
- Text: PRAYOG -> PRAYOGA in docstrings, the manual and test names (the project's new name); new manual sections
  "Using SKFitter from Python", "File formats" and "Licence".

## 1.1.3 (2026-11-17)

Fixes from PRAYOG testing and the NiO 10% set-up. Backward compatible: 1.1.2 fits and configurations give the same
results, except that spin-orbit on DFT bands without spin-orbit now stops with an error (S1).

- Memory of large cells (S2): the on-site, exchange, Stoner, spin-orbit and on-site mixing terms of the fast model are
  stored as their non-zero entries (a sparse (keys x entries) matrix) instead of a dense (keys, D, D) array (6.1 GB for
  the 10% NiO cell: 167 keys, D = 1512), built with `build_hamiltonian(..., onsite_only=True)` (no bond loop; seconds
  instead of minutes), and added to H(k) entry by entry. H(k) is built in batches of k-points (`_k_batch`, about
  256 MB at a time) in `_fast_bands` (fit, check, fit_error_report) and the spin-texture evaluation.
- Spin-orbit on a DFT run without spin-orbit (S1): with `soc = true` (include_soc) and up and down bands that are the
  same (non-spin-polarised or compensated), SKFitter stops: "spin-orbit needs a DFT run with spin-orbit
  (noncollinear); this run has none" (the model doubled bands the data has once: empty conduction bands or no window
  were fitted). On a collinear magnet with different up and down bands it fits and warns "λ is not determined by this
  DFT run (no spin-orbit)".
- Compensated magnets (S4): `workflow.magnetic_from_moments(meta)` (core.magnetism_from_moments) decides magnetism
  from the site moments (any |m| >= 0.5 μB; net may be 0): kind spin-polarised / compensated / non-collinear /
  non-magnetic, range and net moment. Used by `info` ("magnetic: compensated (site moments ±1.61–1.68 μB, net
  0.00)"), `magnetic_possible` (now True for compensated runs), `workflow.model_magnetic(meta, cfg)` and
  `dft_window(..., cfg)`, which counts both spins when SKFitter models the run with both channels (NiO 3%: 444 below /
  260 above, as the fit), and by the fitter's compensated-magnet rule (unchanged: site_classes = "magnetic" with
  magnetic_orbitals). `character --suggest` passes the set-up.
- Orbital order (S6): a saved fit loads strictly into a model whose sites list the same orbitals in another order
  (`SKFitter.align_saved_settings`; on-site mixing matrices permuted to the model's order).
- Spin-orbit per subshell (S3): λ blocks between a listed subshell and an unlisted one of the same family stay (they
  are that subshell's spin-orbit coupling; L vanishes inside dz2 / e_g); documented and tested.
- Lightweight models (S5): `SKFitter.set_exchange(exchange, class_moments)` for objects made with `__new__`;
  `SKModel` keeps the class moments of a Stoner model (`class_moments` in the file) and passes them on.
  test_api_stability covers the derived per-class keys of a Stoner model, class mode from the parameter names on an
  object without `exchange`, the explicit interface, and the new helpers.

## 1.1.2 (2026-11-15)

Fitting-side additions for magnets whose moments vary from site to site. All opt-in; the defaults give the 1.1.1
model and parameter names.

- Stoner-tied exchange: `[model] exchange = "stoner"` (next to "global" and "class"). The exchange splitting of every
  site class is Δ_c,x = I_<El>_<x> × |m_c|, |m_c| = the mean DFT moment of the class's sites (as for
  `site_classes = "magnetic"`: pw.x SCF / VASP OUTCAR or MAGMOM, or `site_moments`), the sign from `moment_signs`;
  one Stoner parameter I (eV/μB) per family or subshell of `magnetic_orbitals` (`I_Ni_d_eg`, `I_Ni_d_t2g`, `I_Ni_s`).
  `stoner_orbitals = { Ni = ["d_t2g", "d_eg"] }` keeps the other families on one global Δ (e.g. Δ_s, which
  `[fit.fix] delta_spin_Ni_s` then fixes). Starts: from a global fit I = Δ / |m_ref| (m_ref = the element's largest
  class moment, the bulk-like sites); from a class fit the least-squares I over its classes (exact when its Δ ∝ |m|);
  a kept global Δ from a class fit = the mean of its class values (`SKFitter.class_start`, used by `start_from` and
  `skfitter check`). Global `delta_spin_*` names of Stoner orbitals in `[fit.initial]` / `[fit.bounds]` / `[fit.fix]`
  are refused with the I names to use. The per-class Δ are derived parameters (`delta_spin_orbit<n>_<El>_<x>`), saved
  in the fit file and the model file; the settings record `exchange`, `stoner_orbitals` and the class moments.
  `skfitter info` (at the starting values), `fit` and `check` print Δ per class with |m|; the report has
  `exchange_per_class`. NiO 19% V_O: I_eg = 5.009, I_t2g = 0.811 eV/μB (the pristine ratios) with Δ_s = -0.350 eV
  fixed reproduce the fixed-Δ Stoner fit (118.3 meV) with 2 Stoner parameters instead of 24 class Δ.
- `SKFitter.shell_start_from_decay(params, fixed_eta=None)`: where the decay-law set has no `eta_<type>` (a fit with
  a fixed η saved as its free parameters), the saved fit's fixed η (its settings' `fixed_eta`, now recorded for
  decay fits with a fixed η), else the model's, instead of 2.5. `start_from` passes the saved settings' value.
- Moment advisory in `skfitter info` and `character --suggest` (advice only, nothing changes): from the DFT site
  moments, (a) a net moment or up / down sites with |m| no site of the other spin has -> moment-blind classes force
  spin-degenerate levels, use `site_classes = "magnetic"`; (b) one element's |m| spread over more than 0.05 μB ->
  `exchange = "class"` or `"stoner"`; the triggering moments are listed (`moment_advice` in the suggestions JSON).
  NiO 19% V_O: (a) and (b); 3%: (b) only (1.609 vs 1.681 μB); pristine: none.
- `workflow.MODEL_OPTIONS` lists "stoner" and `stoner_orbitals`; `workflow.moment_advice`, `advice_lines`,
  `exchange_lines`; `SKFitter.exchange_table`, `stoner_class_deltas`; `core.stoner_key`, `stoner_global_key`.
- tests/test_api_stability.py adds the names PRAYOG uses: `check_soc_orbitals`, `normalise_site_classes` /
  `normalise_exchange`, `global_exchange_key`, `expand_global_exchange`, `class_start`, `shell_start_from_decay`,
  `load_optimised_params(param_file=, strict=)`, `MODEL_OPTIONS`, `describe_fitter` info keys, the fitter's
  `site_classes` / `exchange`, and the settings keys of PRAYOG's class-start file (`site_classes`, `exchange`,
  `site_class_map`, `moment_tol`, `hopping_mode`), checked by loading such a file strictly.

## 1.1.1 (2026-11-14)

Fitting-side correctness fix for magnets whose sites differ in moment. Both new settings are opt-in; with the
defaults the model, its parameter names and saved fits are those of 1.1.0.

- Magnetic site classes: `[model] site_classes = "magnetic"` (default `"structure"`) classes the sites with the
  magnetic space group (spglib `get_magnetic_symmetry_dataset`, collinear site moments) instead of the structure
  alone: an operation joins sites with equal moments, an operation times time reversal sites with opposite
  moments. Antiferromagnetic up / down partners stay one class; sites with different moment sizes and the unequal
  sublattices of a ferrimagnet get their own. Moments from `site_moments`, else the pw.x SCF output (last "Magnetic
  moment per site" block) or VASP (OUTCAR next to vasprun.xml, else MAGMOM), signed by `moment_signs` when given;
  extra sites carry none; `moment_tol` (0.05 μB) keeps numerical noise from splitting classes. The classes are used
  wherever the equivalent-site map was: on-site energies, on-site mixing, spin-orbit / exchange blocks, the fast
  per-bond model, SKModel export, confidence and `skfitter info`.
  NiO 18.75% V_O (ferrimagnetic, 0.47 μB): Ni 9-12 (+1.22 μB) and 25-28 (-1.06 μB) were one class, so every model
  level near E_F was an exact up/down pair; they are now separate (24 classes instead of 12).
- Exchange per class: `[model] exchange = "class"` (default `"global"`) fits `delta_spin_orbit<n>_<El>_<x>` per
  class (x follows `magnetic_orbitals`), δ(site) = sign x class value. Global `delta_spin_<El>_<x>` values in
  `start_from`, `[fit.initial]`, `[fit.bounds]` and `[fit.fix]` fill (or fix) every class; a class split off by the
  moments starts at its structural class's on-site, mixing and exchange values, so the first evaluation reproduces
  the moment-blind fit exactly (`SKFitter.class_start`; `skfitter check` uses it too, so a moment-blind fit can be
  checked on the per-class model: NiO 19% V_O gives the same 141.1 meV).
- A spin-polarised run with equal up and down bands (a compensated antiferromagnet, e.g. NiO with 3% V_O) gives a
  magnetic model when `site_classes = "magnetic"` (before: a non-magnetic model of one channel).
- Fit files record `site_classes`, `exchange`, `moment_tol` and the class map in their settings (only when set);
  a fit made with other settings is not loaded (strict). Model files record `site_classes` / `exchange`; a model
  object built without them reads the per-class exchange from the parameter names (PRAYOG's prayog_tb.sk).
- `skfitter info` and `character --suggest` list the classes with their moments (`site_classes` in
  `<name>_orbital_suggestions.json`); `workflow.describe_fitter` gives them, `workflow.MODEL_OPTIONS` lists the new
  `[model]` keys; `structure.param_map` follows the setting.
- `skfitter.params.all_sets` (the bundled sets as a list); tests/test_api_stability.py now also covers the names
  PRAYOG uses from prayog_tb.sk and its server (`SKFitter` made with `__new__`, `_get_submatrix_hopping`,
  `_pair_shells`, `_kpath_pieces`, `_get_kpath_segments`, `neighbour_pairs`, `pair_shell_distances`,
  `workflow.update_sidecar`, the params functions).

## 1.1.0 (2026-11-14)

Fitting improvements. The properties (electronic: bands, DOS, edges, masses, compare; geometric: Berry and spin Berry
curvature, Wilson loops, Chern numbers, hybrid Wannier centres, AHC, SHC) are those of the released 1.0.0rc5 and
receive correctness fixes only. The Boltzmann and hopping transport written on the development branch were never
released and are not part of SKFitter: they moved to PRAYOG Properties (`boltzmann.transport`, `boltzmann.hopping`),
which runs them on SK fits and Wannier models alike. There is no `skfitter transport` command; `[transport]` and
`[hopping]` tables in a configuration are ignored.

- Extra sites: `[model] extra_sites = { X = [[f1, f2, f3], ...] }` adds basis sites that are not atoms of the DFT run
  (an orbital in a vacancy, an empty sphere, an electride's interstitial quasi-atom). Their orbitals are given under
  `orbitals` (`X = ["s"]`); they bring no electrons and no moment, get one on-site energy per symmetry class and
  their own two-centre integrals by shell (`v_Ni_s-X_s_sss_0`, `v_X_s-X_s_sss_0`, ...). The label must not be an
  element symbol. Saved with the fit and rebuilt for the bands, the model and the export.
- `skfitter character --suggest` with `extra_sites`: the extra-site label is no longer taken for an element missing
  from the structure ("orbitals name elements that are not in the structure: X"). Extra-site orbitals have no DFT
  projections; they are left out of the ranking, kept in the suggested `orbitals` line and listed apart
  (`extra_sites` in `<name>_orbital_suggestions.json`).
- Fast band model: each bond keeps its site block and a sparse map places it in H(k), instead of a dense N x N matrix
  per integral and bond (a 58-atom NiO vacancy supercell: 0.76 GB in place of 16.5 GB). Results unchanged.
- DFT input from one zip (`[dft] archive`, `[dft.extra] archive`; e.g. a PRAYOG Quantum ESPRESSO download): files are
  found by role, errors name missing or ambiguous files. An archive with two runs names the spin member as it names
  the XML. A projwfc `*_down` twin is taken only when the archive has it (spin-orbit runs have `*_up` alone).
- DFT spin texture (`[dft] spin`: QE bands.x lsigma files, VASP projected magnetisation), checked against the bands
  run, and fitted with `[fit] spin_weight`, `spin_window`, `spin_scale`; every fit report has `spin_error_report`.
- VASP: the line-mode k-path is rebuilt from vasprun.xml when no KPOINTS file is given.
- `--workers`: one BLAS thread per worker unless OMP/OPENBLAS/MKL_NUM_THREADS are set (several threads each calling a
  multithreaded OpenBLAS could crash on Windows); `skfitter run` passes `--workers` to the `[[property]]`
  calculations.
- Windows: progress lines fall back to `sys.stdout` when the console handle is invalid (under pytest); the rebuilt
  KPOINTS file is read as UTF-8 in its test.
- `skfitter info` says that the spin of a state in a degenerate pair is not defined.

- On-site mixing fits travel between computers. The `e_mix` matrices were the singular vectors of an SVD, which
  are not unique and differ between linear-algebra libraries (same span, other matrices), so a fit reproduced only
  on the machine that made it (Mn3Ge grid fit: 158 meV there, 716 meV elsewhere). New fits use a canonical basis
  (Gram-Schmidt of the symmetrised elementary matrices in orbital order) and every fit file now carries its matrices
  (`settings.onsite_mix_matrices`), which loading, `start_from`, warm starts and `skfitter check` adopt. Older files
  without them rebuild the SVD basis with a warning: correct on the machine (numpy/LAPACK) that fitted them.
- `SKModel` (Properties, Wannier90 export, wcc) keeps the fit's `soc_orbitals` and `magnetic_orbitals`; before, fits
  with subshell λ or with a family left out lost or changed their spin-orbit terms in the model.
- Spin–orbit coupling per symmetry block: `soc_orbitals` accepts symmetry subshells of the orbital set next to
  families, as `magnetic_orbitals` does. `{ Ir = ["d_t2g", "d_eg"] }` fits `lambda_Ir_d_t2g` (inside t2g) and
  `lambda_Ir_d_eg_d_t2g` (between t2g and e_g); `{ Mn = ["pxy", "pz"] }` fits λ inside pxy and between pxy and pz.
  Blocks in which L vanishes (inside e_g, inside pz) get no parameter. A family listed by name keeps one λ, so
  configurations and saved fits load unchanged; equal block λ reproduce the one-λ model, and `start_from` a one-λ
  fit starts every block at the family's value.
- `skfitter confidence`: checks of a saved fit that decide how far its AHC/SHC can be trusted (skfitter.confidence):
  M1 bands at unseen off-path k-points, M2 gaps near E_F, M3 orbital character against the DFT projections, M4
  basis completeness, M7 conditioning and Löwdin range of a non-orthogonal model; provisional green/amber/red grades
  and `<name>_confidence.json`. `[dft.extra]` takes `projwfc`; a fit with `[dft.extra]` records its held-out k-points.
- `skfitter wbcheck`: the AHC (all components) and chosen SHC components of a saved fit from SKFitter and from
  WannierBerri on the same k-mesh and Fermi energies (T = 0, no refinement), with wall times
  (`_wbcheck.json`, `_wbcheck.png`). WannierBerri (GPL-2.0, optional extra `skfitter[wannierberri]`, not
  bundled) is run by a separate program, `skfitter/external/wb_bridge.py` (GPL-2.0-or-later), in its own process;
  SKFitter does not import it. Mn3Ir orthogonal model, 20³: AHC and SHC agree to 5e-5 S/cm.
- `skfitter export`: the saved fit as a Wannier90 model (`_hr.npz`, `_hr.dat`, `_tb.dat`, `_centres.xyz`) and a
  band check of the written model (read back from the file) against SKFitter's bands on the path, the extra
  k-points and random k-points, and against DFT (`_wannier_check.json`, `_wannier_bands.png`). Orthogonal models
  are exact; non-orthogonal models are written as the Löwdin H, sampled on a mesh chosen automatically for a band
  tolerance (`--mesh auto`, `--tol`), with Wigner-Seitz images. Restored and adapted from the Wannier90 writer
  removed before 1.0.0rc5 (skfitter.wannier).
- Band data off the k-path: `[dft.extra]` (xml, weight, holdout, seed) adds a second QE bands run at listed
  k-points (e.g. a uniform grid off the path, same SCF) to the fit, with a held-out fraction that is only reported.
  The fit report gives `extra_kpoints` (RMSE, near-E_F RMSE and gap errors for the fitted and held-out points).
  Mn3Ir: the path-fitted model has 83 meV RMSE within 1 eV of E_F on 140 grid points against 45 meV on the path.
- Manual: `refine_max_nfev` counts least-squares iterations (the Jacobian evaluations are not counted).
- Gap-weighted fits: new `[fit]` keys `gap_weight` (0 = off), `gap_scale`, `gap_window`, `gap_min`, `gap_max` add
  residuals for the gaps between neighbouring fitted bands near E_F, weighted towards their relative error. The
  Berry curvature goes as 1/gap², so these gaps control the anomalous and spin Hall conductivities. The fit report
  gives the gap errors near E_F (`gaps_near_fermi`: RMS, median relative error, number of band pairs) for every fit.

## 1.0.0rc5 (2026-10-25, review version)

- Hopping and overlap integrals are resolved by element pair: `v_<El1>_<orbital1>-<El2>_<orbital2>_<integral>_<shell>`
  (e.g. `v_Ir_d-Mn_d_dds_0`). Bonds of different element pairs at the same distance (Mn-Mn and Ir-Mn in Mn3Ir,
  Mn-Mn and Te-Te in MnTe) no longer share integrals, and s-p (s-d, p-d, ...) integrals depend on which element
  carries which orbital.
- Neighbour shells are counted per element pair (`_0` = the pair's nearest bond); the decay law refers to each pair's
  nearest bond, with one exponent per pair and integral. `skfitter info` lists the shells of every pair.
- Fits and model files saved with the earlier names (`v_dds_0`, `v_pz.dz2.s_1`) are converted on reading
  (`start_from`, `skfitter check`, model files) and give the same bands.
- `skfitter info`: non-collinear magnetic data are reported as such, with the moment direction of each site.
- `skfitter character --suggest` adds a column with the finest orbital groups the crystal symmetry allows for every
  p, d and f shell, the on-site crystal-field / mixing terms the site symmetry still allows (`onsite_mixing`) and the
  site point group, and prints the model's orbitals split that way (e.g. Mn3Ir: Mn d -> d_t2g, d_eg + 2 on-site
  terms on the 4/mmm sites; Ir d -> d_t2g, d_eg on the m-3m site).
- `skfitter character --suggest` lists the valence shells that have no projection state (no wavefunction in the
  pseudopotential, e.g. Mn 4p and Ir 6p) and, when the weight on no projected orbital is large (at least 3% per
  state and half of what the model cannot carry), notes that the missing character may sit in them and names the
  families to try (Mn3Ir with s, d: 10% per state, "try adding Ir p, Mn p").
- Non-orthogonal fits keep the overlap matrix well conditioned: new `[fit]` key `overlap_floor` (0.05) adds a
  penalty where the smallest eigenvalue of S(k) drops below it. Without it the Mn3Ir fit made S singular at Gamma
  (eigenvalue 4e-9), which pushed four states to ~1e8 eV and out of the fitted window, and `skfitter berry` failed
  on it. The fit report gives the smallest eigenvalue of S(k) (`overlap_min_eig`, on the fitted k-points and on
  random k-points of the zone), and a singular S now gives an error that says what to change. The check on the random k-points is vectorised (Mn3Ir: seconds instead of minutes after the fit).
- The fast-model check at the start of a fit compares the fitted bands only, relative to their size. A nearly
  singular overlap matrix puts a few states at ~1e8 eV, where the two eigensolvers differ by eV; the check then
  failed and the fit fell back to the reference path, some 300 times slower (Mn3Ir non-orthogonal restart). The
  fallback, if it happens, is now also printed on the terminal.
- `skfitter fit`: Ctrl+C stops the fit at the next band evaluation and saves the best parameters found so far (fit
  files, bands and report, marked `"stopped": true`); a second Ctrl+C aborts without saving.
- `start_from` takes precedence over `[fit.initial]`: a warm start keeps every fitted value, and `[fit.initial]` only
  starts the parameters the earlier fit lacks (a note lists the entries it ignores). Before, `[fit.initial]` reset
  them (the Mn3Ir restarts began with four on-site energies back at their initial guesses).
- Spin Hall conductivity in any frame: `spin`, `alpha` and `beta` of a `shc` property take Cartesian vectors as
  well as x / y / z (e.g. spin = [1, 1, 1], alpha = [1, -1, 0], beta = [1, 1, -2] for the frame of a (111) kagome
  plane, as used for Mn3Ir in the literature).
- `skfitter berry --workers N`: the Brillouin-zone sums of the conductivities run on N threads, with a progress line
  for the uniform mesh and for each refinement level (elapsed time, time left). New `[[property]]` key
  `refine_window` (ahc, shc): only bands within that many eV of the scanned Fermi energies trigger the adaptive
  refinement (Mn3Ir 12^3: 55k instead of millions of refined points).
- Examples: the decay-law and per-shell steps use 8 least-squares starts (with 2, MoS2 and MnTe ended in poorer
  minima once the integrals were per element pair).

## 1.0.0rc4 (2026-10-25, review version)

- `[model] soc_orbitals`: choose the orbital families that carry on-site spin-orbit coupling (default: every p, d
  and f family, as before), like `magnetic_orbitals` for the exchange.
- `model_states_only` now works for magnetic data: non-collinear and spin-orbit runs, and collinear magnets with
  spin-up and spin-down projections merged in energy order. `character --suggest` follows it.

## 1.0.0rc3 (2026-10-24, review version)

- `skfitter character CONFIG --suggest [--cutoff W]`: the orbital families the model lacks, ranked over all k-points
  of the fitted bands by their largest weight (absolute), their largest band-averaged weight (weighted) and their
  share of the weight the model cannot carry, with a starting on-site energy, the occupied weight and the parameter
  count of each; prints `orbitals = { ... }` lines to paste into the configuration (nothing is changed automatically).

## 1.0.0rc2 (2026-10-24, review version)

- New property `wcc`: hybrid Wannier charge centres of a plane (Wilson loops along a reciprocal lattice vector), with
  the Chern number of the plane and its Z2 index (Soluyanov-Vanderbilt largest-gap method, cross-checked with fixed
  reference lines). Tested on the Haldane model (C = ±1 / 0), the Kane-Mele model (Z2 = 1 / 0) and the atomic limit.
- `skfitter.properties`: importing one family module directly no longer hides the other calculators.

## 1.0.0rc1 (2026-10-23, review version)

Release candidate for the co-authors' review before submission.

## 1.0.0 (unreleased)

First public release: the `skfitter` command line (info, character, check, fit, bands, berry, run, params), the
`skfitter` Python package (fitting engine, model classes, properties), the eight benchmark examples of the paper
and the scripts that regenerate its figures.
