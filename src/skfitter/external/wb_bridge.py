# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
#
# wb_bridge.py - run WannierBerri on a tight-binding model stored in files, and write the results as JSON.
#
# This script is a separate program. SKFitter (AGPL-3.0-or-later) never imports it or WannierBerri:
# `skfitter wbcheck` writes the model and a job file, runs this script with the same Python interpreter in its own
# process, and reads the JSON it writes. The script imports only numpy and WannierBerri (GPL-2.0), and is licensed under the
# GNU General Public License, version 2 or (at your option) any later version.
#
# Usage:  python wb_bridge.py JOB.json
# JOB.json: {"model": "<seed>_hr.npz" (R, H, lattice, centres), "spin": "<file>.npy" (D, D, 3 Pauli matrices at
#            R = 0) or null, "nk": [n1, n2, n3], "nkfft": [..] or null, "efermi": [...] (eV, model energies),
#            "ahc": true/false, "shc": true/false, "out": "result.json", "workdir": "..."}
# Output: {"version", "ahc": {"sigma": (n_E, 3) S/cm [sigma_yz, sigma_zx, sigma_xy]},
#          "shc": {"sigma": (n_E, 3 alpha, 3 beta, 3 spin) (hbar/e) S/cm}, "mesh", "seconds": {...}}
import json
import os
import sys
import time

import numpy as np


def build_system(model, spin):
    import wannierberri as wb
    from wannierberri.fourier.rvectors import Rvectors
    z = np.load(model)
    R, H = np.asarray(z["R"], int), np.asarray(z["H"], complex)
    lat, centres = np.asarray(z["lattice"], float), np.asarray(z["centres"], float)
    if not any((R == 0).all(axis=1)):                       # R = 0 must be present
        R = np.vstack([R, [0, 0, 0]])
        H = np.concatenate([H, np.zeros((1,) + H.shape[1:], complex)])
    system = wb.system.System_R(silent=True)
    system.real_lattice = lat
    system.num_wann = H.shape[1]
    system.set_wannier_centers(wannier_centers_cart=centres)
    # convention I: phases e^{ik.(R + c_n - c_m)} with the orbital centres c (no intra-site Berry connection),
    # the gauge in which SKFitter computes Berry curvatures
    system.rvec = Rvectors(lattice=lat, iRvec=R, shifts_left_red=system.wannier_centers_red)
    order = [system.rvec.iR(r) for r in R]
    Ham = np.zeros((system.rvec.nRvec,) + H.shape[1:], complex)
    Ham[order] = H
    system.set_R_mat("Ham", Ham)
    if spin is not None:
        S = np.load(spin)
        system.set_R_mat("SS", np.asarray(S, complex), R=[0, 0, 0])
    system.do_at_end_of_init()
    return system


def main(job_file):
    import wannierberri as wb
    from wannierberri import factors
    with open(job_file, encoding="utf-8") as f:
        job = json.load(f)
    t0 = time.time()
    system = build_system(job["model"], job.get("spin"))
    t_build = time.time() - t0
    nk = [int(x) for x in job["nk"]]
    nkfft = job.get("nkfft")
    if nkfft:
        nkfft = [int(x) for x in nkfft]
        div = [n // m for n, m in zip(nk, nkfft)]
        grid = wb.Grid(system, NKdiv=div, NKFFT=nkfft, use_symmetry=False)
    else:
        grid = wb.Grid(system, NK=nk, use_symmetry=False)
    ef = np.asarray(job["efermi"], float)
    calcs = {}
    if job.get("ahc"):
        calcs["ahc"] = wb.calculators.static.AHC(Efermi=ef, kwargs_formula={"external_terms": False})
    if job.get("shc"):
        calcs["shc"] = wb.calculators.static.SHC(Efermi=ef, kwargs_formula={"spin_current_type": "simple",
                                                                             "external_terms": False})
    workdir = job.get("workdir") or os.path.dirname(os.path.abspath(job_file))
    t1 = time.time()
    res = wb.run(system, grid=grid, calculators=calcs, adpt_num_iter=0, use_irred_kpt=False, symmetrize=False,
                 parallel=False, fout_name=os.path.join(workdir, "wb"), print_progress_step_time=1e9)
    t_run = time.time() - t1
    # S/m -> S/cm, read from the constant (e^2/hbar per Angstrom: S/m in recent releases)
    to_cm = 0.01 if abs(abs(factors.factor_ahc) * 0.01 / (2.434134807e-4 * 1e8) - 1.0) < 1e-3 else 1.0
    out = {"version": getattr(wb, "__version__", "?"), "mesh": [int(x) for x in np.asarray(grid.dense).ravel()],
           "nkfft": [int(x) for x in np.asarray(grid.FFT).ravel()],
           "seconds": {"build": t_build, "run": t_run, "total": time.time() - t0}}
    if "ahc" in calcs:
        out["ahc"] = {"sigma": (np.asarray(res.results["ahc"].data, float) * to_cm).tolist()}
    if "shc" in calcs:
        out["shc"] = {"sigma": (np.asarray(res.results["shc"].data, float) * to_cm).tolist()}
    with open(job["out"], "w", encoding="utf-8") as f:
        json.dump(out, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
