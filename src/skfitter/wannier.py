# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Export of a fitted SK model to the Wannier90 formats, and the check that the written model has the same bands.

    from skfitter import wannier as W
    info = W.export(fitter, "out", "mn3ir")      # <seed>_hr.npz, _hr.dat, _tb.dat, _centres.xyz
    rep = W.compare_bands(fitter, info["files"]["npz"], ...)   # written model vs SKFitter (and DFT): path, grid, random

Conventions (Wannier90): H(k) = Σ_R e^{ik·R} H(R), H_mn(R) = <m,0|H|n,R>, R lattice vectors; the orbital positions
(Wannier centres) are written separately (``_centres.xyz`` and the diagonal of the position matrix at R = 0 in
``_tb.dat``). This is the periodic gauge; SKFitter's own H(k) uses the orbital-centre gauge
exp(ik·(R + c_n - c_m)), which differs by the diagonal phase diag(e^{ik·c}): the bands are the same, and Berry-phase
codes that are given the centres (WannierBerri with the centres in _tb.dat) recover the orbital-centre gauge.

Energies are relative to the DFT Fermi level (0 = E_F) unless ``absolute=True`` (E_F added on the diagonal).

The basis is the one of skfitter.properties (Kernel): site by site, each site's orbitals with spin up, then with spin
down (spinful models). An orthogonal model is written exactly: its H(R) blocks are the fitted on-site and hopping
blocks. A non-orthogonal model is written as its Löwdin-orthogonalised H = S^-1/2 H S^-1/2 (what SKFitter
diagonalises for Berry phases), which has an infinite range: it is sampled on a k-mesh and Fourier transformed,
with every H(R) element put on the image R of its mesh class that is closest in real space (|R + c_n - c_m|; shared
equally between images at the same distance - Wannier90's use_ws_distance). The bands of the written model then
deviate from the model's by an amount that falls with the mesh; compare_bands measures it. mesh="auto" raises the
mesh (12, 16, 20, 24, ...) until the bands within 1 eV of E_F agree to ``tol`` (RMS, random k-points). Blocks whose
largest element is below ``cut`` (eV) are dropped.

How far the Löwdin H reaches depends on how close S(k) comes to singular: for Mn3Ir (smallest eigenvalue of S
0.15) it is still 0.1 eV at 12-16 Å and 3 meV at 25-40 Å, so a 20x20x20 mesh (thousands of R blocks) is needed for
0.3 meV. The text formats then run to GB (every block holds all D² elements); the compressed ``_hr.npz`` (R, H(R),
centres, lattice) is always written, and the text files only below ``max_text_mb``.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np

HEADER = "written by SKFitter {version}: {what}"


# ------------------------------------------------------------------------------------------------ H(R) of a model
def kernel_of(fitter, params=None):
    """The skfitter.properties Kernel of the fitted model (its basis, centres and exact H(R) / S(R))."""
    from skfitter.model.sk import SKModel
    from skfitter.properties.services.bloch import Kernel
    return Kernel(SKModel.from_fitter(fitter, params))


AUTO_MESHES = (12, 16, 20, 24, 28)        # auto_blocks's meshes per periodic direction


def periodic_axes(kernel):
    """[bool] * 3: the lattice directions the model's hoppings (and overlaps) reach. Along the others (a 2D layer's
    vacuum direction, a slab, a chain's transverse directions) H(R) has no R-component, so a k-mesh needs 1 point."""
    return [int(r) > 0 for r in kernel.reach]


def periodic_mesh(kernel, mesh):
    """A given k-mesh reduced to 1 along the directions the model does not hop in: (mesh, note); the note is "" when
    nothing was reduced. The same rule (and note) as PRAYOGA's export (products/skfitter.py, before 1.1.4)."""
    periodic = periodic_axes(kernel)
    out = [int(m) if p else 1 for m, p in zip(mesh, periodic)]
    note = "" if out == [int(m) for m in mesh] else (
        f"k-mesh {'×'.join(map(str, mesh))} reduced to {'×'.join(map(str, out))}: the model has no hopping along "
        + ", ".join(f"a{i + 1}" for i, p in enumerate(periodic) if not p) + ".")
    return out, note


def _auto_note(kernel):
    flat = [i for i, p in enumerate(periodic_axes(kernel)) if not p]
    return ("automatic k-mesh, 1 along " + ", ".join(f"a{i + 1}" for i in flat)
            + f" (no hopping along {'it' if len(flat) == 1 else 'them'})") if flat else ""


def default_mesh(kernel):
    """A k-mesh for sampling a non-orthogonal model: at least 12, and 6 × the hopping reach + 6, per periodic axis;
    1 along an axis the model does not hop in."""
    return [max(12, 6 * int(r) + 6) if int(r) > 0 else 1 for r in kernel.reach]


def hr_blocks(kernel, mesh=None, ws=True, cut=1e-5):
    """
    ({R (tuple): H(R) (D, D)}, mesh used or None). Orthogonal models: exact (mesh None). Non-orthogonal: Löwdin H
    sampled on ``mesh`` (default_mesh) and Fourier transformed; ``ws`` puts every element on its nearest image;
    blocks whose largest element is below ``cut`` (eV) are dropped.
    """
    if not kernel.non_orthogonal:
        return {tuple(int(x) for x in r): np.array(h) for r, h in zip(kernel.R, kernel.HR)}, None
    mesh = [int(m) for m in (mesh or default_mesh(kernel))]
    D = kernel.D
    lat = np.asarray(kernel.lattice, float)
    B = 2 * np.pi * np.linalg.inv(lat).T                                   # reciprocal vectors (rows)
    frac = np.stack(np.meshgrid(*[np.arange(n) / n for n in mesh], indexing="ij"), -1).reshape(-1, 3)
    k = frac @ B
    Hk = kernel.H(k)                                                       # orbital-centre gauge
    u = np.exp(1j * (k @ kernel.centres.T))                                # -> periodic (R) gauge
    Hk = u[:, :, None] * Hk * u.conj()[:, None, :]
    HR = np.fft.fftn(Hk.reshape(*mesh, D, D), axes=(0, 1, 2)) / len(k)    # HR[r] = Σ_k e^{-ik·r} H(k) / N
    del Hk
    out = {}

    def add(R, M):
        R = tuple(int(x) for x in R)
        if R in out:
            out[R] = out[R] + M
        else:
            out[R] = M
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    dc = kernel.centres[None, :, :] - kernel.centres[:, None, :]           # (D, D, 3): c_n - c_m
    for r in itertools.product(*[range(n) for n in mesh]):
        h = HR[r]
        if np.max(np.abs(h)) < 1e-10:
            continue
        base = np.array([x if x <= n // 2 else x - n for x, n in zip(r, mesh)])   # centred representative
        if not ws:
            add(base, h)
            continue
        images = base[None, :] + shifts * np.array(mesh)[None, :]          # (27, 3)
        dist = np.linalg.norm((images @ lat)[:, None, None, :] + dc[None], axis=-1)   # (27, D, D)
        dmin = dist.min(axis=0)
        near = dist <= dmin[None] + 1e-6 * (1.0 + dmin[None])
        share = near / near.sum(axis=0)[None]                              # equal shares between tied images
        for i in np.nonzero(near.any(axis=(1, 2)))[0]:
            add(images[i], h * share[i])
    out = {R: M for R, M in out.items() if np.max(np.abs(M)) >= max(float(cut), 1e-10)}
    return out, mesh


def _random_k(lat, n, seed):
    kf = np.random.default_rng(seed).uniform(-0.5, 0.5, (int(n), 3))
    return kf, kf @ (2 * np.pi * np.linalg.inv(np.asarray(lat, float)).T)


def band_rms_near_fermi(blocks, model_bands, lat, n=100, seed=1, window=1.0):
    """RMS (eV) over the bands within ``window`` of E_F of the blocks' bands against ``model_bands(k_cart)``."""
    kf, kc = _random_k(lat, n, seed)
    Es, Ew = model_bands(kc), bands_of_blocks(blocks, kf)
    near = np.abs(Es) < window
    return float(np.sqrt(np.mean((Ew - Es)[near] ** 2)))


def auto_blocks(kernel, model_bands, tol=1e-3, ws=True, cut=1e-5, meshes=AUTO_MESHES, log=print):
    """hr_blocks on growing meshes until the bands within 1 eV of E_F agree to ``tol`` eV (RMS, random k): n (at least
    2 × reach + 2) along each periodic direction, 1 along a direction the model does not hop in.
    Returns (blocks, mesh, [(mesh, rms eV, n_R), ...])."""
    tried = []
    for n in meshes:
        mesh = [max(n, 2 * int(r) + 2) if int(r) > 0 else 1 for r in kernel.reach]
        blocks, used = hr_blocks(kernel, mesh, ws, cut)
        err = band_rms_near_fermi(blocks, model_bands, kernel.lattice)
        tried.append((used, err, len(blocks)))
        log(f"[skfitter] mesh {used[0]}x{used[1]}x{used[2]}: {len(blocks)} R blocks, bands within 1 eV of E_F "
            f"{1e3 * err:.2f} meV RMS from the model's")
        if err <= tol:
            break
    return blocks, used, tried


def bands_of_blocks(blocks, k_frac):
    """Eigenvalues (n, D) of Σ_R e^{2πi k·R} H(R) at fractional k."""
    k_frac = np.asarray(k_frac, float).reshape(-1, 3)
    Rs = np.array(list(blocks), float)
    M = np.array(list(blocks.values()))
    out = []
    for s in range(0, len(k_frac), 256):
        P = np.exp(2j * np.pi * (k_frac[s:s + 256] @ Rs.T))
        H = np.einsum("kr,rij->kij", P, M)
        out.append(np.linalg.eigvalsh(0.5 * (H + H.conj().transpose(0, 2, 1))))
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------------ files
def _fmt_degeneracies(n):
    out, line = [], []
    for i in range(n):
        line.append(f"{1:5d}")
        if len(line) == 15 or i == n - 1:
            out.append("".join(line) + "\n")
            line = []
    return "".join(out)


def write_hr(path, blocks, D, comment):
    """Wannier90 ``_hr.dat``: header, num_wann, nrpts, degeneracies (all 1: the Wigner-Seitz shares are already in
    H(R)), then 'R1 R2 R3 m n Re Im' with m running fastest."""
    Rs = sorted(blocks)
    mm, nn = np.meshgrid(np.arange(1, D + 1), np.arange(1, D + 1), indexing="ij")
    m_f, n_f = mm.ravel(order="F"), nn.ravel(order="F")
    with open(path, "w", encoding="utf-8") as f:
        f.write(comment[:200] + "\n")
        f.write(f"{D:12d}\n{len(Rs):12d}\n")
        f.write(_fmt_degeneracies(len(Rs)))
        for R in Rs:
            h = blocks[R]
            hr, hi = h.real.ravel(order="F"), h.imag.ravel(order="F")
            f.write("".join(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}{m:5d}{n:5d}{a:16.10f}{b:16.10f}\n"
                            for m, n, a, b in zip(m_f, n_f, hr, hi)))
    return path


def write_tb(path, blocks, lattice, centres, comment):
    """Wannier90 ``_tb.dat``: lattice (Å), num_wann, nrpts, degeneracies, H(R) blocks, then the position matrix
    blocks (diagonal at R = 0: the orbital centres, Å)."""
    D = len(centres)
    Rs = sorted(blocks)
    mm, nn = np.meshgrid(np.arange(1, D + 1), np.arange(1, D + 1), indexing="ij")
    m_f, n_f = mm.ravel(order="F"), nn.ravel(order="F")
    with open(path, "w", encoding="utf-8") as f:
        f.write(comment[:200] + "\n")
        for v in np.asarray(lattice, float):
            f.write(f"  {v[0]:16.10f} {v[1]:16.10f} {v[2]:16.10f}\n")
        f.write(f"  {D}\n  {len(Rs)}\n")
        f.write(_fmt_degeneracies(len(Rs)))
        for R in Rs:
            h = blocks[R]
            hr, hi = h.real.ravel(order="F"), h.imag.ravel(order="F")
            f.write(f"\n{R[0]:5d} {R[1]:5d} {R[2]:5d}\n")
            f.write("".join(f"{m:5d} {n:5d} {a:18.10e} {b:18.10e}\n" for m, n, a, b in zip(m_f, n_f, hr, hi)))
        for R in Rs:
            f.write(f"\n{R[0]:5d} {R[1]:5d} {R[2]:5d}\n")
            lines = []
            for m, n in zip(m_f, n_f):
                if R == (0, 0, 0) and m == n:
                    c = centres[m - 1]
                    lines.append(f"{m:5d} {n:5d} {c[0]:16.10f} 0.0 {c[1]:16.10f} 0.0 {c[2]:16.10f} 0.0\n")
                else:
                    lines.append(f"{m:5d} {n:5d} 0.0 0.0 0.0 0.0 0.0 0.0\n")
            f.write("".join(lines))
    return path


def write_centres(path, centres, structure=None, comment=""):
    """``_centres.xyz`` as Wannier90 writes it: the D centres (X), then the atoms."""
    with open(path, "w", encoding="utf-8") as f:
        n_atoms = len(structure) if structure is not None else 0
        f.write(f"{len(centres) + n_atoms}\n{comment[:200]}\n")
        for c in centres:
            f.write(f"X  {c[0]:16.10f} {c[1]:16.10f} {c[2]:16.10f}\n")
        if structure is not None:
            for site in structure:
                c = site.coords
                f.write(f"{site.specie.symbol:2s} {c[0]:16.10f} {c[1]:16.10f} {c[2]:16.10f}\n")
    return path


def read_hr(path):
    """{R: H(R)} and num_wann from a Wannier90 ``_hr.dat`` (degeneracies divided out)."""
    with open(path, encoding="utf-8") as f:
        f.readline()
        D = int(f.readline())
        nR = int(f.readline())
        deg = []
        while len(deg) < nR:
            deg += [int(x) for x in f.readline().split()]
        data = np.loadtxt(f)
    data = data.reshape(nR, D * D, 7)
    out = {}
    for i in range(nR):
        R = tuple(int(x) for x in data[i, 0, :3])
        h = np.zeros((D, D), complex)
        m, n = data[i, :, 3].astype(int) - 1, data[i, :, 4].astype(int) - 1
        h[m, n] = (data[i, :, 5] + 1j * data[i, :, 6]) / deg[i]
        out[R] = h
    return out, D


def write_npz(path, blocks, lattice, centres, comment, mesh=None):
    Rs = sorted(blocks)
    H = np.array([blocks[R] for R in Rs])
    if mesh is not None:                                   # sampled model: single precision is ample (~1e-6 eV)
        H = H.astype(np.complex64)
    np.savez_compressed(path, R=np.array(Rs, int), H=H, lattice=np.asarray(lattice),
                        centres=np.asarray(centres), comment=np.array(comment),
                        mesh=np.array(mesh if mesh is not None else [0, 0, 0]))
    return path


def read_blocks(path):
    """{R: H(R)} from ``_hr.npz`` or ``_hr.dat``."""
    if str(path).endswith(".npz"):
        z = np.load(path)
        return {tuple(int(x) for x in R): h for R, h in zip(z["R"], z["H"])}
    return read_hr(path)[0]


def text_size_mb(n_R, D):
    """Approximate size of the _hr.dat (MB) and the _tb.dat (MB)."""
    return n_R * D * D * 47 / 1e6, n_R * D * D * (49 + 46) / 1e6


def export(fitter, directory, seed, mesh=None, ws=True, absolute=False, formats=("npz", "hr", "tb"), params=None,
           tol=1e-3, cut=1e-5, max_text_mb=500.0, log=print):
    """
    Write the fitted model as ``<seed>_hr.npz`` (compressed: R, H(R), lattice, centres), ``<seed>_hr.dat`` and
    ``<seed>_tb.dat`` (Wannier90 text; skipped above ``max_text_mb``) and ``<seed>_centres.xyz`` in ``directory``.
    Non-orthogonal models: ``mesh`` = [n1, n2, n3], or None / "auto" to raise it until the bands within 1 eV of
    E_F agree to ``tol`` eV; either way 1 along a direction the model does not hop in (periodic_mesh; a given mesh is
    reduced with a note). Returns {files, skipped, D, n_R, mesh (None: exact), tried, absolute, efermi, kernel, blocks,
    mesh_note}.
    """
    from skfitter import __version__
    os.makedirs(directory, exist_ok=True)
    kernel = kernel_of(fitter, params)
    tried, note = [], ""
    if kernel.non_orthogonal and (mesh is None or mesh == "auto"):
        blocks, used, tried = auto_blocks(kernel, lambda kc: np.linalg.eigvalsh(fitter._tb_orthogonal_hamiltonians(kc)),
                                          tol=tol, ws=ws, cut=cut, log=log)
        note = _auto_note(kernel)
    else:
        if kernel.non_orthogonal and mesh not in (None, "auto"):
            mesh, note = periodic_mesh(kernel, mesh)
            if note:
                log("[skfitter] " + note)
        blocks, used = hr_blocks(kernel, None if mesh == "auto" else mesh, ws, cut)
    ef = float(getattr(fitter, "efermi", 0.0) or 0.0)
    if absolute:
        R0 = (0, 0, 0)
        blocks[R0] = blocks.get(R0, np.zeros((kernel.D, kernel.D), complex)) + ef * np.eye(kernel.D)
    what = (("exact H(R)" if used is None else f"Loewdin H(R) from a {used[0]}x{used[1]}x{used[2]} k-mesh")
            + (f", energies in eV (absolute, E_F = {ef:.4f})" if absolute else ", energies in eV relative to E_F"))
    comment = HEADER.format(version=__version__, what=what)
    files, skipped = {}, {}
    if "npz" in formats:
        files["npz"] = write_npz(os.path.join(directory, f"{seed}_hr.npz"), blocks, kernel.lattice, kernel.centres,
                                 comment, used)
    mb_hr, mb_tb = text_size_mb(len(blocks), kernel.D)
    for fmt, mb, writer in (("hr", mb_hr, lambda p: write_hr(p, blocks, kernel.D, comment)),
                            ("tb", mb_tb, lambda p: write_tb(p, blocks, kernel.lattice, kernel.centres, comment))):
        if fmt not in formats:
            continue
        if mb > max_text_mb:
            skipped[fmt] = round(mb)
            log(f"[skfitter] {seed}_{fmt}.dat not written: it would be ~{mb:.0f} MB ({len(blocks)} R blocks of "
                f"{kernel.D}x{kernel.D}); raise max_text_mb (--max-mb) or use the _hr.npz")
            continue
        files[fmt] = writer(os.path.join(directory, f"{seed}_{fmt}.dat"))
    files["centres"] = write_centres(os.path.join(directory, f"{seed}_centres.xyz"), kernel.centres,
                                     getattr(fitter, "structure", None), comment)
    return {"files": files, "skipped": skipped, "D": int(kernel.D), "n_R": len(blocks), "mesh": used,
            "tried": [{"mesh": t[0], "rms_near_fermi_meV": 1e3 * t[1], "n_R": t[2]} for t in tried],
            "absolute": bool(absolute), "efermi": ef, "kernel": kernel, "blocks": blocks, "mesh_note": note}


# ------------------------------------------------------------------------------------------------ band check
def _stats(a, b, ref, window=1.0):
    d = np.abs(a - b)
    near = np.abs(ref) < window
    return {"max_meV": 1e3 * float(d.max()), "rms_meV": 1e3 * float(np.sqrt(np.mean(d ** 2))),
            "max_near_fermi_meV": 1e3 * float(d[near].max()) if near.any() else float("nan"),
            "rms_near_fermi_meV": 1e3 * float(np.sqrt(np.mean(d[near] ** 2))) if near.any() else float("nan")}


def compare_bands(fitter, hr_file, absolute=False, n_random=200, seed=0, png=None, title=""):
    """
    Bands of the written model (read back from ``hr_file``: _hr.npz or _hr.dat) against SKFitter's own bands, on the DFT k-path, on the
    extra k-points ([dft.extra], if any) and on random k-points of the zone; and both against the DFT bands on the
    path (the fitted window). Differences in meV (max, RMS, max within 1 eV of E_F). ``png``: a band plot along the
    path (DFT, SKFitter, written model) with the difference below.
    """
    blocks = read_blocks(hr_file)
    D = next(iter(blocks.values())).shape[0]
    lat = np.asarray(fitter.structure.lattice.matrix, float)
    ef = float(getattr(fitter, "efermi", 0.0) or 0.0) if absolute else 0.0
    inv_B = lat.T / (2 * np.pi)                                             # Cartesian k -> fractional

    def model_bands(k_cart):
        return np.linalg.eigvalsh(fitter._tb_orthogonal_hamiltonians(k_cart))

    sets = {"path": np.asarray(fitter.kpoints, float)}
    ex = getattr(fitter, "extra", None)
    if ex:
        sets["extra"] = np.concatenate([ex["k_fit"], ex["k_test"]])
    sets["random"] = _random_k(lat, n_random, seed)[1]
    out = {"file": os.path.basename(hr_file), "num_wann": D, "n_R": len(blocks), "sets": {}}
    keep = {}
    for name, kc in sets.items():
        Ew = bands_of_blocks(blocks, kc @ inv_B) - ef
        Es = model_bands(kc)
        if Ew.shape != Es.shape:
            raise ValueError(f"The written model has {Ew.shape[1]} bands, SKFitter's {Es.shape[1]}.")
        out["sets"][name] = {"n_k": int(len(kc)), **_stats(Ew, Es, Es)}
        keep[name] = (Ew, Es)
    Ew, Es = keep["path"]
    tb, dft = Ew[:, fitter.target_tb_band_indices], np.asarray(fitter.target_dft_bands, float)
    sk = Es[:, fitter.target_tb_band_indices]
    rms = lambda a: 1e3 * float(np.sqrt(np.nanmean((a - dft) ** 2)))
    near = np.abs(np.nan_to_num(dft, nan=9.0)) < 1.0
    out["vs_dft_path"] = {"skfitter_rmse_meV": rms(sk), "written_rmse_meV": rms(tb),
                          "skfitter_near_fermi_meV": 1e3 * float(np.sqrt(np.nanmean(((sk - dft) ** 2)[near]))),
                          "written_near_fermi_meV": 1e3 * float(np.sqrt(np.nanmean(((tb - dft) ** 2)[near])))}
    if png:
        _plot(fitter, Ew, Es, png, title)
        out["png"] = os.path.basename(png)
    return out


def _plot(fitter, Ew, Es, png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skfitter import workflow as J
    try:
        seg = fitter._get_kpath_segments()
    except Exception:  # noqa: BLE001
        seg = []
    try:
        ax_info = J.compute_path_axis(fitter.kpoints, seg)
        x, ticks = ax_info["x"], list(ax_info["ticks"])
        labels = ax_info["tick_labels"] or [""] * len(ticks)
    except Exception:  # noqa: BLE001
        x, ticks, labels = np.arange(len(Ew)), [], []
    x = np.asarray(x, float)
    kc = np.asarray(fitter.kpoints, float)
    jumps = [i for i in range(1, len(x)) if abs(x[i] - x[i - 1]) < 1e-12 and np.linalg.norm(kc[i] - kc[i - 1]) > 1e-6]

    def split(y):                       # NaN between the two sides of a jump (X|M), so no line joins them
        y = np.asarray(y, float)
        xs, ys = list(x), list(y)
        for i in reversed(jumps):
            xs.insert(i, x[i])
            ys.insert(i, np.nan)
        return np.array(xs), np.array(ys)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    dft = np.asarray(fitter.target_dft_bands, float)
    for b in range(dft.shape[1]):
        a1.plot(x, dft[:, b], ".", color="0.6", ms=3, label="DFT" if b == 0 else None)
    for b in range(Es.shape[1]):
        a1.plot(*split(Es[:, b]), "-", color="tab:blue", lw=1.4, label="SKFitter" if b == 0 else None)
        a1.plot(*split(Ew[:, b]), "--", color="tab:red", lw=1.0, label="written model" if b == 0 else None)
    lo, hi = np.nanmin(dft) - 0.5, np.nanmax(dft) + 0.5
    a1.set_ylim(lo, hi)
    a1.axhline(0, color="k", lw=0.6, ls=":")
    a1.set_ylabel(r"$E - E_F$ (eV)")
    a1.legend(loc="upper right", fontsize=8)
    a1.set_title(title, fontsize=10)
    win = (Es >= lo) & (Es <= hi)
    diff = np.where(win, np.abs(Ew - Es), 0.0).max(axis=1)
    a2.semilogy(*split(np.maximum(diff, 1e-14)), color="k", lw=1)
    a2.set_ylabel(r"max $|\Delta E|$ (eV)")
    for a in (a1, a2):
        for t in ticks:
            a.axvline(t, color="0.8", lw=0.6)
    a2.set_xticks(ticks)
    a2.set_xticklabels(labels)
    a2.set_xlim(x[0], x[-1])
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    plt.close(fig)


def write_report(path, info, rep):
    out = {"num_wann": info["D"], "n_R": info["n_R"], "mesh": info["mesh"], "mesh_scan": info.get("tried"),
           "absolute": info["absolute"], "efermi": info["efermi"], "mesh_note": info.get("mesh_note", ""),
           "files": {k: os.path.basename(v) for k, v in info["files"].items()},
           "not_written_MB": info.get("skipped") or {}, **rep}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return path


# ------------------------------------------------------------------------------------------------ WannierBerri
BRIDGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "wb_bridge.py")


def wannierberri_status(python=None):
    """{ok, version, message}: can the bridge's interpreter import WannierBerri (release 26 or later)? Checked in a
    separate process; SKFitter itself never imports WannierBerri."""
    import subprocess
    import sys
    import tempfile
    exe = python or sys.executable   # (in the temporary folder: importing WannierBerri writes wannierberri.out there)
    try:
        r = subprocess.run([exe, "-c", "import warnings; warnings.simplefilter('ignore'); import wannierberri as wb; "
                                       "print(getattr(wb, '__version__', '?'))"],
                           capture_output=True, text=True, timeout=300, cwd=tempfile.gettempdir())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "version": None, "message": f"could not start {exe}: {exc}"}
    if r.returncode != 0:
        return {"ok": False, "version": None,
                "message": "WannierBerri is not installed for this Python: pip install wannierberri (release 26 or "
                           "later; GPL-2.0, a separate program that SKFitter runs but does not include)"}
    v = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "?"
    try:
        major = int(v.split(".")[0])
    except ValueError:
        major = 0
    if major < 26:
        return {"ok": False, "version": v, "message": f"WannierBerri {v} is too old for the bridge (needs 26 or later)"}
    return {"ok": True, "version": v, "message": ""}


def uniform_energies(E, max_points: int = 200001):
    """Fermi energies for a T = 0 run of WannierBerri's static calculators (AHC, SHC without tetrahedra), which bin
    each state at ceil((E - E0) / dE) on a grid they take as evenly spaced (26.11 refuses an uneven list; 1.5-1.8 and
    26.3-26.10 put the values of an uneven list on the wrong energies - e.g. a linspace with E_F = 0 added).
    Returns (grid, index): an even list is returned as it is (index None); an uneven one becomes the coarsest even
    grid holding every point (linspace(-0.3, 0.3, 12) and 0: 23 points), with grid[index] = the asked energies.
    More than ``max_points`` points -> ValueError. The same rule as PRAYOGA's kT = 0 fix (prayoga_wb uniform_energies)."""
    E = np.asarray(E, float)
    u = np.unique(E)
    if len(u) == len(E) and np.all(np.diff(E) > 0) and (len(E) <= 2 or np.allclose(
            E, E[0] + (E[1] - E[0]) * np.arange(len(E)), rtol=0, atol=1e-9 * (E[1] - E[0]))):
        return E, None
    if len(u) == 1:
        return u, np.zeros(len(E), int)
    span = u[-1] - u[0]
    tol = 1e-9 * max(span, 1.0)
    step = 0.0
    for d in np.diff(u):                                  # a common spacing (Euclid on floats, to within tol)
        a, b = (d, step) if d >= step else (step, d)
        while b > tol:
            a, b = b, a % b
            if b > a - tol:
                b = 0.0
        step = a
    n = int(round(span / step)) + 1 if step > tol else max_points + 1
    if n > max_points:
        raise ValueError("WannierBerri at T = 0 needs evenly spaced Fermi energies, and these have no common spacing "
                         f"(within {max_points} points): use an energy grid that holds E_F = 0 (an odd number of "
                         "points on a range symmetric about 0, or a range with 0 on the grid)")
    grid = u[0] + step * np.arange(n)
    index = np.rint((E - u[0]) / step).astype(int)
    if not np.allclose(grid[index], E, rtol=0, atol=max(tol, 1e-6 * step)):
        raise ValueError("WannierBerri at T = 0 needs evenly spaced Fermi energies: these could not be placed on one "
                         "grid")
    return grid, index


def run_wannierberri(npz, workdir, nk, efermi, ahc=True, spin=None, nkfft=None, python=None, log=print):
    """
    Run the WannierBerri bridge (external/wb_bridge.py, a separate GPL-2.0-or-later program) in its own process on
    the model ``npz`` (_hr.npz). ``spin``: (D, D, 3) Pauli matrices of the model's basis (then the SHC tensor is
    computed too). Returns the bridge's JSON: ahc.sigma (n_E, 3) S/cm [yz, zx, xy], shc.sigma (n_E, alpha, beta,
    spin) (hbar/e) S/cm, mesh, seconds, version; plus 'wall' (s, including the start of the process). The Fermi
    energies need not be evenly spaced: WannierBerri runs on uniform_energies' even grid and the results are returned
    at the asked energies ('efermi'; 'efermi_grid': the number of grid points it ran on).
    """
    import subprocess
    import sys
    import time
    os.makedirs(workdir, exist_ok=True)
    grid, index = uniform_energies(efermi)
    job = {"model": os.path.abspath(npz), "spin": None, "nk": [int(x) for x in nk],
           "nkfft": [int(x) for x in nkfft] if nkfft else None, "efermi": [float(x) for x in grid],
           "ahc": bool(ahc), "shc": spin is not None, "out": os.path.join(workdir, "wb_result.json"),
           "workdir": os.path.abspath(workdir)}
    if spin is not None:
        job["spin"] = os.path.join(workdir, "wb_spin.npy")
        np.save(job["spin"], np.asarray(spin, complex))
    jf = os.path.join(workdir, "wb_job.json")
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=1)
    t0 = time.time()
    r = subprocess.run([python or sys.executable, BRIDGE, jf], capture_output=True, text=True, cwd=workdir)
    with open(os.path.join(workdir, "wb_log.txt"), "w", encoding="utf-8") as f:
        f.write(r.stdout + "\n" + r.stderr)
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-8:])
        import re
        miss = re.findall(r"No module named '([\w.]+)'", r.stderr or "")
        if miss:
            mod = miss[-1].split(".")[0]
            tail = (f"WannierBerri needs the package '{mod}', which is not installed: pip install {mod}\n" + tail)
        if r.returncode in (-9, 137):
            tail = ("killed by the system, most likely out of memory: use a smaller FFT sub-grid (--nkfft) or a "
                    "coarser Löwdin mesh (--tol)\n" + tail)
        raise RuntimeError(f"WannierBerri failed (exit {r.returncode}); log in {workdir}/wb_log.txt:\n{tail}")
    with open(job["out"], encoding="utf-8") as f:
        out = json.load(f)
    if index is not None:                                  # back to the asked energies
        for key in ("ahc", "shc"):
            if out.get(key) and out[key].get("sigma") is not None:
                out[key]["sigma"] = np.asarray(out[key]["sigma"], float)[index].tolist()
    out["efermi"] = [float(x) for x in np.asarray(efermi, float)]
    out["efermi_grid"] = int(len(grid))
    out["wall"] = time.time() - t0
    return out
