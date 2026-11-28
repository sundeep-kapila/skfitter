# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""The DFT spin texture: <sigma_x>, <sigma_y>, <sigma_z> of every band at every k-point of a spinor (spin-orbit or
non-collinear) run, read from Quantum ESPRESSO or VASP into one form:

    {"code", "sx", "sy", "sz": (nk, nb) arrays, "energies": (nk, nb) eV (absolute), "kpoints": (nk, 3),
     "kpoint_units": "2pi/alat (Cartesian)" or "fractional", "site": (nk, nb, nsites, 3) or None,
     "pairs": (nk, nb) bool, "pair_rule": str, "source": [files]}

Quantum ESPRESSO: bands.x with lsigma(1:3) = .true. on the bands run writes <filband> (the energies) and <filband>.1,
.2, .3, each '&plot nbnd= N, nks= M /' then per k-point its coordinates (Cartesian, 2 pi / alat) and nbnd values in
fixed-width columns. The values are the spin <S_x,y,z> in units of hbar (at most 1/2: a QE 7.5 WSe2 run gives 0.500 at
the K valence-band top); read_qe doubles them, so sigma is the Pauli expectation value (at most 1), as for VASP. bands.x needs lsym = .false. and no_overlap = .true. so the bands
stay in ascending energy as in pw.x's XML; check_against() verifies that against the bands run.

VASP (LSORBIT or LNONCOLLINEAR, LORBIT >= 10): vasprun.xml's projections hold the total weight and m_x, m_y, m_z per
ion and orbital. The band's spin is sum m / sum weight over the PAW spheres (so the direction is exact and the length
an estimate); 'site' keeps m per ion (summed over orbitals) - the sublattice spin bands.x does not give.

Degenerate pairs: where inversion and time reversal (or P.T in an antiferromagnet) make every band a pair, the spin of
one state of a pair is arbitrary (any mix is an eigenstate). An unsymmetrised run splits such pairs by up to several
meV; mark_pairs flags two neighbouring bands as a pair when they lie within `tol` eV and their spins nearly cancel.
"""
from __future__ import annotations

import os
import re

import numpy as np

_NUM = re.compile(r"[-+]?\d+\.\d*(?:[eEdD][-+]?\d+)?")
PAIR_TOL_EV = 0.010                 # largest splitting of a pair (unsymmetrised runs: EuMn2Bi2 up to 6.6 meV)
PAIR_CANCEL = 0.25                  # |s_n + s_m| <= PAIR_CANCEL * max(|s_n|, |s_m|): the spins nearly cancel


class SpinError(ValueError):
    """The spin files cannot be read or do not fit the bands they belong to."""


def read_filband(path: str):
    """(k-points (nks, 3), values (nks, nbnd)) of a bands.x filband file or one of its lsigma files."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        raise SpinError(f"cannot read {path}: {exc}") from exc
    m = re.search(r"&plot\s+nbnd\s*=\s*(\d+)\s*,\s*nks\s*=\s*(\d+)\s*/", text, re.I)
    if not m:
        raise SpinError(f"{os.path.basename(path)}: not a bands.x file (no '&plot nbnd=..., nks=... /' line)")
    nbnd, nks = int(m.group(1)), int(m.group(2))
    nums = [float(x.replace("D", "E").replace("d", "e")) for x in _NUM.findall(text[m.end():])]
    need = nks * (3 + nbnd)
    if len(nums) < need:
        raise SpinError(f"{os.path.basename(path)}: {len(nums)} numbers, {nks} k-points x (3 + {nbnd}) expected")
    a = np.array(nums[:need]).reshape(nks, 3 + nbnd)
    return a[:, :3], a[:, 3:]


QE_SPIN_TO_SIGMA = 2.0              # bands.x writes <S> = <sigma> / 2 (hbar units)


def read_qe(energies_path: str) -> dict:
    """The spin texture of bands.x: `energies_path` is the filband file; its .1 .2 .3 sit next to it (<S> in hbar,
    returned as <sigma> = 2 <S>)."""
    k, e = read_filband(energies_path)
    out = {"code": "espresso", "energies": e, "kpoints": k, "kpoint_units": "2pi/alat (Cartesian)", "site": None,
           "source": [energies_path] + [energies_path + s for s in (".1", ".2", ".3")]}
    for i, ax in enumerate("xyz", 1):
        kk, s = read_filband(f"{energies_path}.{i}")
        if s.shape != e.shape or not np.allclose(kk, k, atol=1e-4):
            raise SpinError(f"{os.path.basename(energies_path)}.{i}: {s.shape[0]} k-points x {s.shape[1]} bands "
                            f"(or other k-points); the energies file has {e.shape[0]} x {e.shape[1]}")
        out["s" + ax] = QE_SPIN_TO_SIGMA * s
    return _finish(out)


def from_vasp_arrays(weights, magnetisation, energies, kpoints, min_weight: float = 0.05) -> dict:
    """The spin texture from VASP's projections: weights (nk, nb, nions, norb), magnetisation (nk, nb, nions, norb,
    3), energies (nk, nb) eV, fractional kpoints (nk, 3). States whose projected weight is below min_weight (mostly
    outside the PAW spheres) get NaN."""
    w = np.asarray(weights, float).sum(axis=(2, 3))
    site = np.asarray(magnetisation, float).sum(axis=3)                       # (nk, nb, nions, 3)
    m = site.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where((w > min_weight)[..., None], m / w[..., None], np.nan)
    out = {"code": "vasp", "energies": np.asarray(energies, float), "kpoints": np.asarray(kpoints, float),
           "kpoint_units": "fractional", "site": site, "sx": s[..., 0], "sy": s[..., 1], "sz": s[..., 2],
           "source": []}
    return _finish(out)


def read_vasp(vasprun_path: str) -> dict:
    """The spin texture of a spinor VASP run, with the k-point selection SKFitter uses for its bands."""
    from pymatgen.io.vasp import Vasprun
    from skfitter import workflow as J
    try:
        vr = Vasprun(vasprun_path, parse_dos=False, parse_eigen=True, parse_projected_eigen=True,
                     parse_potcar_file=False)
    except TypeError:
        vr = Vasprun(vasprun_path, parse_dos=False, parse_eigen=True, parse_projected_eigen=True)
    params = getattr(vr, "parameters", {}) or {}
    if not (params.get("LSORBIT") or params.get("LNONCOLLINEAR")):
        raise SpinError("vasprun.xml is a collinear run (no LSORBIT / LNONCOLLINEAR): its spin is up / down along "
                        "SAXIS, there is no spin texture to read")
    mag = getattr(vr, "projected_magnetisation", None)
    proj = getattr(vr, "projected_eigenvalues", None)
    if mag is None or not proj:
        raise SpinError("vasprun.xml has no projected magnetisation (run with LORBIT = 10 or 11)")
    from pymatgen.electronic_structure.core import Spin
    kfrac = np.asarray(vr.actual_kpoints, float)
    sel = J.vasp_kpoint_selection(vr, kfrac)
    e = np.asarray(vr.eigenvalues[Spin.up][:, :, 0], float)
    out = from_vasp_arrays(np.asarray(proj[Spin.up])[sel], np.asarray(mag)[sel], e[sel], kfrac[sel])
    out["source"] = [vasprun_path]
    return out


def mark_pairs(e, sx, sy, sz, tol: float = PAIR_TOL_EV, cancel: float = PAIR_CANCEL):
    """(nk, nb) True for the states that form a degenerate pair with a neighbouring band (see the module notes)."""
    e = np.asarray(e, float)
    s = np.stack([np.asarray(sx, float), np.asarray(sy, float), np.asarray(sz, float)], axis=-1)
    s = np.nan_to_num(s)
    close = np.abs(np.diff(e, axis=1)) < tol
    a, b = s[:, :-1], s[:, 1:]
    big = np.maximum(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1))
    opposite = np.linalg.norm(a + b, axis=-1) <= cancel * np.maximum(big, 1e-12)
    pair = close & opposite
    out = np.zeros(e.shape, bool)
    out[:, :-1] |= pair
    out[:, 1:] |= pair
    return out


def _finish(st: dict) -> dict:
    st["pairs"] = mark_pairs(st["energies"], st["sx"], st["sy"], st["sz"])
    st["pair_rule"] = (f"neighbouring bands within {PAIR_TOL_EV * 1e3:g} meV whose spins cancel to "
                       f"{PAIR_CANCEL:g} of the larger")
    return st


def check_against(st: dict, energies_eV, tol_eV: float = 0.01, band_offset: int = 0) -> None:
    """SpinError unless the spin texture belongs to these bands: same k-points count, at least as many bands, and the
    same energies (absolute, eV; bands.x prints three decimals) from band `band_offset` on."""
    E = np.asarray(energies_eV, float)
    se = st["energies"]
    if se.shape[0] != E.shape[0]:
        raise SpinError(f"the spin texture has {se.shape[0]} k-points, the bands run {E.shape[0]}")
    nb = min(E.shape[1] - band_offset, se.shape[1])
    if nb <= 0:
        raise SpinError("the spin texture and the bands share no band")
    d = np.abs(se[:, :nb] - E[:, band_offset:band_offset + nb])
    if d.max() > tol_eV:
        k, n = np.unravel_index(int(d.argmax()), d.shape)
        raise SpinError(f"the spin texture's energies differ from the bands run by up to {d.max() * 1e3:.0f} meV "
                        f"(k-point {k + 1}, band {n + band_offset + 1}): not the same run, or bands.x reordered the "
                        "bands (run it with no_overlap = .true.)")


def summary(st: dict, fermi_eV=None, window: float = 1.0) -> dict:
    """Size, the share of states in degenerate pairs, and the largest |<sigma>| within `window` eV of E_F."""
    s = np.sqrt(np.nan_to_num(st["sx"]) ** 2 + np.nan_to_num(st["sy"]) ** 2 + np.nan_to_num(st["sz"]) ** 2)
    near = np.ones(s.shape, bool) if fermi_eV is None else np.abs(st["energies"] - fermi_eV) <= window
    single = near & ~st["pairs"]
    return {"code": st["code"], "kpoints": int(s.shape[0]), "bands": int(s.shape[1]),
            "pairs_share": round(float(st["pairs"].mean()), 3),
            "max_norm_near_fermi": round(float(s[single].max()), 3) if single.any() else None,
            "per_site": st.get("site") is not None}
