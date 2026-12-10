# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""How far an anomalous / spin Hall conductivity computed from a fitted SK model can be trusted: checks of the model
against the DFT data that matter for Berry-phase responses (``skfitter confidence``).

A band fit can be good on the k-path and still give a wrong AHC/SHC (Mn3Ir: fits of similar band error gave
-40 ... -580 S/cm). The Berry curvature depends on the eigenvectors and on the small gaps near E_F everywhere in the
zone, so the checks look there:

  M1  bands away from the fitted data: RMSE near E_F at DFT k-points off the path that the fit did not use
      ([dft.extra]: all of them for a fit made without them, the held-out ones otherwise), and its ratio to the
      path RMSE in the same window;
  M2  gaps near E_F: errors of the gaps between neighbouring bands (5-500 meV, pair centre within ``window`` of E_F),
      RMS and median relative error, and the model/DFT ratio of the small gaps (5-50 meV), which dominate the
      Berry curvature (~1/gap^2);
  M3  orbital character near E_F: for every state within the energy window, its weights on the model's orbital
      families (element, l) from the model's (Löwdin) eigenvector and from the DFT projections (projwfc.x / PROCAR,
      normalised to the same channels; families without a projection state in the DFT are left out of the comparison and
      the model's weight on them is reported), compared by the total-variation distance 0.5 Σ|w_TB - w_DFT| (0: same
      character, 1: none in common); graded on the median and on the 90th percentile (the tail: a few states of
      wrong character can carry the whole Berry curvature, e.g. the K-valley valence tops of MoS2), with the channels
      that are off on average and the worst states. Graded at the finest resolution the projections allow: the
      model's orbital groups (dz2 / d_e1 / d_e2, pz / pxy, ...) for m-resolved projections, (l, j, |mj|) for spin-orbit
      projections (projwfc.x with a fully relativistic pseudopotential has no m-resolved weights); the shell-level
      numbers are reported next to it;
  M4  basis completeness near E_F: the DFT weight on projected orbital families the model lacks (graded), and
      the weight on no projected orbital at all (reported: it may be a family the model has but the pseudopotential
      cannot project, such as Mn 4p, or one the model lacks);
  M7  conditioning of a non-orthogonal model: smallest eigenvalue of S(k) on the path and on random k-points, and
      the range of the Löwdin-orthogonalised H (largest coupling beyond the SK neighbour range), which is what a
      Berry-phase calculation actually uses.

Energy window: ``erange`` (lo, hi) when given - the energies where the response is to be quoted, which is what a
grade is about (MoS2: green from the gap to +0.9 eV, amber once the K-valley valence tops, whose SHC the paper fit
misses, are in); otherwise ``window`` (eV) around E_F for a metal; for a model with a gap at E_F in the path DFT bands (an
insulator, E_F mid-gap) from ``window`` below the valence-band top to ``window`` above the conduction-band bottom, so
that the band-edge states, where the response of a doped or gated insulator lives, are in it.
M2 grades only with at least MIN_GAP_PAIRS gaps (its small-gap ratio with MIN_SMALL_GAPS), else it reports them.

Each metric gets a verdict (green / amber / red) from the thresholds in THRESHOLDS; the overall verdict is the
worst of M1, M2 and M3 (M4 and M7 are flagged when not green). Calibration (path data, window 0.5 eV): the Fe and Pt
models of the SKFitter paper, whose AHC / SHC are within 16% / 5% of first-principles values, are green on M2-M4
(gap median 9% / 5%, Fe small-gap ratio 0.85 over 39 gaps; character median 0.00 / 0.01); the Mn3Ir models, whose
AHC is ~2x off, are red on M2 (median 23-35%, small gaps 2.7-3.4x too large). M3 separates less sharply for
one-element crystals (few channels). M1 (off-path grids, Fe 10^3 and Pt 16^3): the unseen RMSE near E_F is 38 and
49 meV, about 3x the path RMSE for both, so M1 is graded on the absolute RMSE and the ratio is only reported; Mn3Ir
fits without off-path data reach 92-116 meV.
"""
from __future__ import annotations

import numpy as np

THRESHOLDS = {
    # metric: (green if <=, amber if <=) ; larger is worse
    "M1_rmse_meV": (60.0, 100.0),        # unseen-point RMSE near E_F (the ratio to the path RMSE is reported only:
                                         # ~3x for the Fe and Pt paper models, whose AHC/SHC are good)
    "M2_median_relative": (0.15, 0.30),  # median |gap error| / gap near E_F
    "M2_small_gap_log_ratio": (np.log(1.5), np.log(2.0)),   # |log(model/DFT)| of the 5-50 meV gaps (median)
    "M3_median_tvd": (0.10, 0.20),       # median total-variation distance of the orbital character
    "M3_p90_tvd": (0.20, 0.30),          # its 90th percentile (Fe/Pt <= 0.18; MoS2 path 0.23; Mn3Ir 0.36-0.40)
    # below the shell ((l, j, |mj|) or orbital groups) the distances are larger: calibrated on 7 fits (5 Nov 2026):
    # Fe, Pt (AHC/SHC good) median <= 0.08, p90 <= 0.29; MoS2 band-edge window 0.15-0.22 / 0.27-0.32 (SHC ~0 in both
    # models there), over its SHC range 0.25 / 0.54-0.65; Mn3Ir 0.21-0.29 / 0.47-0.58; Mn3Ge 0.25-0.31 / 0.39-0.56;
    # EuMn2Bi2 0.36-0.55 / 0.61 (all wrong). Provisional: two positive controls.
    "M3_median_tvd_fine": (0.10, 0.25),
    "M3_p90_tvd_fine": (0.30, 0.40),
    "M4_missing": (0.03, 0.08),          # mean DFT weight the model cannot carry (states within the window)
    "M7_tail_meV": (10.0, 50.0),         # largest Löwdin coupling beyond the SK range
}
M7_SMIN = (0.3, 0.1)                     # smallest eigenvalue of S: green if >=, amber if >=
ORDER = {"green": 0, "amber": 1, "red": 2, "n/a": -1}


def _grade(value, key):
    if value is None or not np.isfinite(value):
        return "n/a"
    g, a = THRESHOLDS[key]
    return "green" if value <= g else "amber" if value <= a else "red"


def _worst(*grades):
    gs = [g for g in grades if g in ("green", "amber", "red")]
    return max(gs, key=ORDER.get) if gs else "n/a"


GAP_MIN = 0.05            # eV: a gap at E_F at least this wide makes the window relative to the band edges


def energy_window(Edft, window):
    """(lo, hi, reference): window around E_F = 0, or from the band edges when the DFT bands have a gap at E_F."""
    E = np.asarray(Edft, float)
    E = E[np.isfinite(E)]
    below, above = E[E <= 0.0], E[E > 0.0]
    if below.size and above.size and above.min() - below.max() >= GAP_MIN:
        vbm, cbm = float(below.max()), float(above.min())
        return vbm - window, cbm + window, f"band edges (gap {cbm - vbm:.3f} eV at E_F: VBM {vbm:+.3f}, CBM {cbm:+.3f} eV)"
    return -float(window), float(window), "E_F"


def _in(E, win):
    """States inside the window: (lo, hi), or a number w for -w ... w around E_F."""
    lo, hi = (-float(win), float(win)) if np.isscalar(win) else (win[0], win[1])
    E = np.nan_to_num(np.asarray(E, float), nan=1e3)
    return (E > lo) & (E < hi)


# ------------------------------------------------------------------------------------------------ helpers
def basis_channels(fitter):
    """Rows of the model's H (spin included) -> channel index, and the channel list [(element, family)]."""
    chans, row_chan = [], []
    for i, subs in enumerate(fitter.site_orbitals):
        el = fitter.structure[i].specie.symbol
        for sub in subs:
            c = (el, fitter.FAMILY_MAP[sub])
            if c not in chans:
                chans.append(c)
            row_chan += [chans.index(c)] * fitter.SUB_ORBITALS[sub]["dim"]
    row_chan = np.array(row_chan, int)
    D = fitter.total_dim
    if D == 2 * len(row_chan):                                  # spinful: N up, then N down
        row_chan = np.concatenate([row_chan, row_chan])
    return chans, row_chan


def _degenerate_average(E, W, tol=1e-3):
    """Average the rows of W (n_states, ...) within groups of (near-)degenerate energies E (sorted)."""
    W = W.copy()
    g = np.concatenate([[0], np.cumsum(np.diff(E) > tol)])
    for gi in np.unique(g):
        m = g == gi
        if m.sum() > 1:
            W[m] = W[m].mean(axis=0)
    return W


def model_states(fitter, k_cart, chans, row_chan, vectors=False):
    """Energies (n_k, nb) and channel weights (n_k, nb, n_chan) of the fitted window of the model at k_cart
    (and the eigenvectors (n_k, rows, nb) with ``vectors``)."""
    H = fitter._tb_orthogonal_hamiltonians(np.asarray(k_cart, float))
    E, U = np.linalg.eigh(H)
    idx = list(fitter.target_tb_band_indices)
    E, U = E[:, idx], U[:, :, idx]
    w = np.abs(U) ** 2                                          # (k, rows, bands)
    C = np.zeros((E.shape[0], E.shape[1], len(chans)))
    for c in range(len(chans)):
        C[:, :, c] = w[:, row_chan == c, :].sum(axis=1)
    for k in range(E.shape[0]):
        C[k] = _degenerate_average(E[k], C[k])
    return (E, C, U) if vectors else (E, C)


# ------------------------------------------------------------------------------------------------ finer channels (M3)
_L_OF = {"s": 0, "p": 1, "d": 2, "f": 3}


def jm_states(fam):
    """|l j mj> of a shell as columns V (2(2l+1) x 2(2l+1)) over the shell's real orbitals x spin (spin-up block, then
    spin-down, as SKFitter's H), from SKFitter's own L matrices (J^2 and J_z eigenvectors), and their (j, mj)."""
    from skfitter.core import SKFitter
    l = _L_OF[fam]
    n = 2 * l + 1
    L = [np.zeros((1, 1))] * 3 if l == 0 else SKFitter._get_angular_momentum_matrices(fam)
    S = [0.5 * np.array([[0, 1], [1, 0]]), 0.5 * np.array([[0, -1j], [1j, 0]]), 0.5 * np.diag([1.0, -1.0])]
    J = [np.kron(np.eye(2), np.asarray(La, complex)) + np.kron(Sa, np.eye(n)) for La, Sa in zip(L, S)]
    J2 = sum(Ja @ Ja for Ja in J)
    _, V = np.linalg.eigh(J2 + 1e-3 * J[2])
    jj = np.real(np.einsum("in,ij,jn->n", V.conj(), J2, V))
    mj = np.real(np.einsum("in,ij,jn->n", V.conj(), J[2], V))
    j = np.round(-0.5 + np.sqrt(0.25 + jj), 1)
    return V, [(float(a), float(np.round(2 * b) / 2)) for a, b in zip(j, mj)]


def fine_channels(fitter, dft):
    """The resolution M3 can use with these DFT projections, below (element, l): 'subgroup' - the model's orbital
    groups (dz2 / d_e1 / d_e2, pz / pxy, d_t2g / d_eg ...) when the projections are m-resolved (VASP LORBIT = 11, QE
    without spin-orbit); 'jmj' - (l, j, |mj|) for spin-orbit projections (QE fully relativistic: no m-resolved
    weights exist there); None otherwise. Returns (mode, channels)."""
    from skfitter.workflow import SUB_TO_PROJ
    if dft is None:
        return None, []
    meta = dft["meta"]
    if meta.get("jm_cols") and dft.get("Pjm"):
        els = []
        for i, subs in enumerate(fitter.site_orbitals):
            el = fitter.structure[i].specie.symbol
            for fam in {fitter.FAMILY_MAP[x] for x in subs}:
                for (l, j, a) in meta["jm_cols"]:
                    if l == _L_OF[fam] and (el, l, j, a) not in els:
                        els.append((el, l, j, a))
        return "jmj", els
    names = meta.get("orbital_names") or []
    if len(names) >= 9:
        chans = []
        for i, subs in enumerate(fitter.site_orbitals):
            el = fitter.structure[i].specie.symbol
            for sub in subs:
                if all(c in names for c in SUB_TO_PROJ.get(sub, [None])) and (el, sub) not in chans:
                    chans.append((el, sub))
        return "subgroup", chans
    return None, []


def model_fine_weights(fitter, U, mode, fchans):
    """(k, bands, channel) weights of the model's eigenvectors U (k, rows, bands) on the fine channels."""
    from skfitter.core import sub_basis
    C = np.zeros((U.shape[0], U.shape[2], len(fchans)))
    idx = {c: i for i, c in enumerate(fchans)}
    N = fitter.base_dim
    spinful = fitter.total_dim == 2 * N
    for i, subs in enumerate(fitter.site_orbitals):
        el = fitter.structure[i].specie.symbol
        off = fitter.site_offsets[i]
        rows_of, pos = {}, off
        for sub in subs:
            d = fitter.SUB_ORBITALS[sub]["dim"]
            rows_of[sub] = list(range(pos, pos + d))
            pos += d
        if mode == "subgroup":
            for sub, rows in rows_of.items():
                c = idx.get((el, sub))
                if c is None:
                    continue
                rr = rows + ([N + r for r in rows] if spinful else [])
                C[:, :, c] += (np.abs(U[:, rr, :]) ** 2).sum(axis=1)
            continue
        for fam in sorted({fitter.FAMILY_MAP[x] for x in subs}):
            fsubs = [x for x in subs if fitter.FAMILY_MAP[x] == fam]
            B = np.vstack([sub_basis(x) for x in fsubs])                    # (rows, 2l+1)
            rows = sum((rows_of[x] for x in fsubs), [])
            n = B.shape[1]
            V, labels = jm_states(fam)
            T = np.zeros((2 * n, 2 * len(rows)))
            T[:n, :len(rows)] = B.T
            T[n:, len(rows):] = B.T
            A = V.conj().T @ T                                               # (2n, 2 rows)
            amp = np.einsum("sr,krb->ksb", A, U[:, rows + [N + r for r in rows], :])
            w = np.abs(amp) ** 2
            for s_, (j, mj) in enumerate(labels):
                c = idx.get((el, _L_OF[fam], j, abs(mj)))
                if c is not None:
                    C[:, :, c] += w[:, s_, :]
    return C


def dft_fine_weights(fitter, dft, mode, fchans):
    """(k, bands, channel) DFT weights on the fine channels (fitted window), normalised to them."""
    from skfitter.workflow import SUB_TO_PROJ
    meta = dft["meta"]
    sym = [s["symbol"] for s in meta["sites"]]
    idx = list(fitter.target_indices)
    if mode == "jmj":
        P = fitter_bands(fitter, dft["Pjm"]["up"], dft)[:, idx]
        cols = [tuple(c) for c in meta["jm_cols"]]
        get = lambda ch: [cols.index(ch[1:])] if ch[1:] in cols else []
    else:
        P = fitter_bands(fitter, dft["P"]["up"], dft)[:, idx]
        names = meta["orbital_names"]
        get = lambda ch: [names.index(x) for x in SUB_TO_PROJ.get(ch[1], []) if x in names]
    C = np.zeros((P.shape[0], P.shape[1], len(fchans)))
    for c, ch in enumerate(fchans):
        rows = [i for i, s_ in enumerate(sym) if s_ == ch[0]]
        cc = get(ch)
        if rows and cc:
            C[:, :, c] = P[:, :, rows][:, :, :, cc].sum(axis=(2, 3))
    return C


def fine_label(mode, ch):
    if mode == "jmj":
        el, l, j, a = ch
        return f"{el} {'spdf'[l]} j={j:g} |mj|={a:g}"
    return f"{ch[0]} {ch[1]}"


def projectable_channels(chans, *dfts):
    """Mask over chans: False for a (element, family) whose valence shell has no projection state in the DFT
    (e.g. Mn 4p with a pseudopotential without a 4p wavefunction: its weight shows up on no orbital). From the
    projwfc.x state labels (meta['projected_shells']) of any of the data dicts; all True when unknown."""
    from skfitter import core as S
    shells = next((d["meta"].get("projected_shells") for d in dfts if d is not None and d["meta"].get("projected_shells")),
                  None)
    if not shells:
        return np.ones(len(chans), bool), {}
    unproj = S.unprojected_valence_shells(shells)
    bad = {(el, x[-1].lower()) for el, v in unproj.items() for x in v}
    return np.array([c not in bad for c in chans]), unproj


def fitter_bands(fitter, arr, dft=None):
    """A DFT array over bands (n_k, n_bands, ...) of one channel, aligned with the fitter's band list: a compensated
    magnet modelled with both spin channels (site_classes = "magnetic"; up and down bands equal, so the data keep one
    channel) is fitted to the spin-doubled list sort(up + down), in which band j is band j // 2 of the single channel;
    np.repeat(arr, 2, axis=1) gives that list, so fitter.target_indices index it as they index the fit. ``dft``: the
    data dict the array comes from; when it holds a separate spin-down channel nothing is doubled."""
    arr = np.asarray(arr, float)
    if not getattr(fitter, "is_magnetic", False) or getattr(fitter, "include_soc", False):
        return arr
    if dft is not None and (dft.get("E") or {}).get("down") is not None:
        return arr
    nb = arr.shape[1]
    allE = getattr(fitter, "_all_dft_energies", None)
    n_all = np.asarray(allE).shape[1] if allE is not None and np.ndim(allE) == 2 else None
    idx = list(getattr(fitter, "target_indices", []) or [])
    doubled = (n_all == 2 * nb) if n_all is not None else bool(idx) and nb <= max(idx) < 2 * nb
    return np.repeat(arr, 2, axis=1) if doubled else arr


def dft_states(fitter, dft, chans):
    """DFT energies (n_k, nb) of the fitted window and the weights on the model's channels (normalised to them),
    the weight on all model channels and the total projected weight, from a data dict with projections (P)."""
    meta = dft["meta"]
    P = dft.get("P") or {}
    if not P or not meta.get("has_projection", bool(P)):
        return None
    if dft["E"].get("down") is not None:
        raise ValueError("orbital character: collinear spin-polarised data are not supported yet")
    E = fitter_bands(fitter, dft["E"]["up"], dft)
    Pa = fitter_bands(fitter, P["up"], dft)                     # (k, bands, sites, families)
    sym = [s["symbol"] for s in meta["sites"]]
    fam = meta.get("family_cols") or {}
    idx = list(fitter.target_indices)
    E = E[:, idx]
    Pw = Pa[:, idx]
    C = np.zeros((E.shape[0], E.shape[1], len(chans)))
    for c, (el, f) in enumerate(chans):
        rows = [i for i, s in enumerate(sym) if s == el]
        cols = list(fam.get(f, []))
        if rows and cols:
            C[:, :, c] = Pw[:, :, rows][:, :, :, cols].sum(axis=(2, 3))
    total = Pw.sum(axis=(2, 3))
    on_model = C.sum(axis=2)                                    # weight on the model's (projectable) channels
    for k in range(E.shape[0]):
        C[k] = _degenerate_average(E[k], C[k])
    Cn = C / np.maximum(on_model[:, :, None], 1e-12)
    return {"E": E, "C": Cn, "on_model": on_model, "total": total}


DOUBLET_TB = 5e-4          # a model pair this close is degenerate by symmetry (Kramers, P·T) ...
DOUBLET_DFT = 0.010        # ... and a DFT gap below this is then taken as the same doublet, split by an
#                            unsymmetrised DFT run (EuMn2Bi2: up to 6.6 meV), not as a gap


def _gap_stats(Etb, Edft, window, gmin=0.005, gmax=0.5, small=0.05):
    dD, dT = np.diff(Edft, axis=1), np.diff(Etb, axis=1)
    mid = 0.5 * (Edft[:, 1:] + Edft[:, :-1])
    sel = np.isfinite(dD) & (dD >= gmin) & (dD <= gmax) & _in(mid, window)
    doublet = sel & (dT < DOUBLET_TB) & (dD < DOUBLET_DFT)
    sel = sel & ~doublet
    if not sel.any():
        return {"n_pairs": 0, "n_doublets_left_out": int(doublet.sum())}
    err = dT[sel] - dD[sel]
    rel = np.abs(err) / dD[sel]
    sm = sel & (dD < small)
    ratio = (dT[sm] / dD[sm]) if sm.any() else np.array([])
    return {"n_pairs": int(sel.sum()), "n_doublets_left_out": int(doublet.sum()),
            "rms_meV": 1e3 * float(np.sqrt(np.mean(err ** 2))),
            "median_relative": float(np.median(rel)), "n_small": int(sm.sum()),
            "small_gap_ratio_median": float(np.median(ratio)) if len(ratio) else None,
            "small_gap_log_ratio": float(np.median(np.abs(np.log(np.maximum(ratio, 1e-6))))) if len(ratio) else None}


def _rms_near(Etb, Edft, window):
    m = _in(Edft, window)
    return 1e3 * float(np.sqrt(np.mean((Etb - Edft)[m] ** 2))) if m.any() else float("nan")


MIN_SMALL_GAPS = 10       # M2 grades the small-gap ratio only with at least this many 5-50 meV gaps
MIN_GAP_PAIRS = 10        # ... and the median gap error only with at least this many gaps (MoS2 at +-0.5 eV of a
#                           mid-gap E_F: one gap, which made M2 red)
MIN_PROJECTED = 0.5        # M3 uses states with at least this DFT weight on the model's orbitals (the rest: M4)


def _character_stats(Ctb, Cdft, Edft, chans, window, on_model=None, proj=None):
    if proj is not None and not proj.all():                    # compare on the channels the DFT can project
        un_model = Ctb[:, :, ~proj].sum(axis=2)
        Ctb = Ctb[:, :, proj] / np.maximum(Ctb[:, :, proj].sum(axis=2, keepdims=True), 1e-12)
        Cdft = Cdft[:, :, proj] / np.maximum(Cdft[:, :, proj].sum(axis=2, keepdims=True), 1e-12)
        chans = [c for c, ok in zip(chans, proj) if ok]
    else:
        un_model = None
    near = _in(Edft, window)
    m = near & (on_model >= MIN_PROJECTED) if on_model is not None else near
    if not m.any():
        return {"n_states": 0, "n_left_out": int(near.sum())}
    tvd = 0.5 * np.abs(Ctb - Cdft).sum(axis=2)
    bias = (Ctb - Cdft)[m].mean(axis=0)
    order = np.argsort(-np.abs(bias))
    extra = {"model_weight_unprojectable": float(un_model[m].mean())} if un_model is not None else {}
    return {"n_states": int(m.sum()), "n_left_out": int((near & ~m).sum()), **extra,
            "median_tvd": float(np.median(tvd[m])),
            "p90_tvd": float(np.percentile(tvd[m], 90)), "mean_tvd": float(tvd[m].mean()),
            "channel_bias": [{"channel": f"{chans[i][0]} {chans[i][1]}", "model_minus_dft": float(bias[i])}
                             for i in order[:6]],
            "_tvd": tvd, "_mask": m}


def _worst_states(tvd, mask, Edft, kfrac, idx0, n=8):
    flat = np.argsort(-np.where(mask, tvd, -1.0), axis=None)[:n]
    out = []
    for f in flat:
        k, b = np.unravel_index(f, tvd.shape)
        if not mask[k, b]:
            break
        out.append({"k_index": int(k), "k_frac": [round(float(x), 4) for x in kfrac[k]], "band": int(idx0 + b),
                    "E_eV": round(float(Edft[k, b]), 4), "tvd": round(float(tvd[k, b]), 3)})
    return out


def loewdin_tail(fitter, mesh=None):
    """Largest |H_mn(R)| (eV) of the Löwdin-orthogonalised H beyond the SK neighbour range (|R + c_n - c_m| >
    cutoff + 0.1 Å), sampled on ``mesh`` (default 12 per periodic axis); 0 for an orthogonal model."""
    if not fitter.non_orthogonal:
        return 0.0, None
    from skfitter import wannier as W
    K = W.kernel_of(fitter)
    mesh = mesh or [12 if r > 0 else 1 for r in K.reach]
    blocks, used = W.hr_blocks(K, mesh, ws=True, cut=1e-6)
    lat = np.asarray(K.lattice, float)
    dc = K.centres[None, :, :] - K.centres[:, None, :]
    rc = float(fitter.cutoff_radius) + 0.1
    tail = 0.0
    for R, h in blocks.items():
        d = np.linalg.norm((np.array(R, float) @ lat)[None, None, :] + dc, axis=-1)
        far = d > rc
        if far.any():
            tail = max(tail, float(np.abs(h[far]).max()))
    return tail, used


# ------------------------------------------------------------------------------------------------ report
def report(fitter, dft_path, dft_extra=None, extra_fitted=False, test_index=None, window=0.5, tail_mesh=None,
           erange=None):
    """
    The confidence checks of a fitted model (``fitter.opt_params``). ``dft_path``: the data dict of the path run
    (with projections for M3/M4); ``dft_extra``: the data dict of an off-path run (k-points, energies and, if
    present, projections) or None; ``extra_fitted``: whether the fit used those points ([dft.extra]) – then only
    ``test_index`` (the held-out points) count as unseen. Returns a dict (JSON-safe) with the metrics, verdicts and
    the worst states. ``erange`` (lo, hi) in eV relative to E_F: grade the states in this range instead of the
    window (the energies over which an AHC/SHC is to be quoted, e.g. the range of its sigma(E) curve).
    """
    out = {"window_eV": float(window), "thresholds": {k: list(v) for k, v in THRESHOLDS.items()},
           "metrics": {}, "notes": []}
    chans, row_chan = basis_channels(fitter)
    out["channels"] = [f"{el} {f}" for el, f in chans]
    B = fitter.structure.lattice.reciprocal_lattice.matrix
    # ---- path
    kp = np.asarray(fitter.kpoints, float)
    Etb_p, Ctb_p, U_p = model_states(fitter, kp, chans, row_chan, vectors=True)
    Edft_p = np.asarray(fitter.target_dft_bands, float)
    if erange is not None:
        lo, hi = sorted(float(x) for x in erange)
        ref = "requested range"
    else:
        lo, hi, ref = energy_window(Edft_p, float(window))
    win = (lo, hi)
    out["energy_window_eV"] = [lo, hi]
    out["window_reference"] = ref
    path_rms = _rms_near(Etb_p, Edft_p, win)
    path_rms1 = _rms_near(Etb_p, Edft_p, (-1.0, 1.0))
    gaps_p = _gap_stats(Etb_p, Edft_p, win)
    # ---- unseen k-points
    unseen = None
    if dft_extra is not None:
        kx = np.asarray(dft_extra["kcart"], float)
        n = len(kx)
        if extra_fitted:
            mask = np.zeros(n, bool)
            if test_index:
                mask[np.asarray(test_index, int)] = True
            else:
                out["notes"].append("The fit used the extra k-points and none were held out: M1/M2 have no unseen "
                                    "points (refit with [dft.extra] holdout > 0).")
        else:
            mask = np.ones(n, bool)
        Ex_all = fitter_bands(fitter, dft_extra["E"]["up"], dft_extra)[:, list(fitter.target_indices)]
        if mask.any():
            Etb_x, Ctb_x = model_states(fitter, kx[mask], chans, row_chan)
            Edft_x = Ex_all[mask]
            unseen = {"n_k": int(mask.sum()), "fitted_with_extra": bool(extra_fitted),
                      "rmse_near_meV": _rms_near(Etb_x, Edft_x, win),
                      "rmse_1eV_meV": _rms_near(Etb_x, Edft_x, (-1.0, 1.0)),
                      "gaps": _gap_stats(Etb_x, Edft_x, win)}
    else:
        out["notes"].append("No off-path DFT k-points ([dft.extra]): M1 needs them; M2 and M3 use the path only.")
    # ---- M1
    if unseen:
        ratio = unseen["rmse_near_meV"] / path_rms if path_rms > 0 else float("nan")
        g = _grade(unseen["rmse_near_meV"], "M1_rmse_meV")
        out["metrics"]["M1"] = {"title": "bands at unseen off-path k-points", "path_rmse_near_meV": path_rms,
                                "unseen_rmse_near_meV": unseen["rmse_near_meV"], "ratio": ratio,
                                "path_rmse_1eV_meV": path_rms1, "unseen_rmse_1eV_meV": unseen["rmse_1eV_meV"],
                                "n_unseen_k": unseen["n_k"], "grade": g}
    else:
        out["metrics"]["M1"] = {"title": "bands at unseen off-path k-points", "path_rmse_near_meV": path_rms,
                                "path_rmse_1eV_meV": path_rms1, "grade": "n/a"}
    # ---- M2
    gsets = {"path": gaps_p}
    if unseen:
        gsets["unseen"] = unseen["gaps"]
    grades = []
    for name, v in gsets.items():
        if v.get("n_pairs", 0) >= MIN_GAP_PAIRS:
            grades.append(_grade(v["median_relative"], "M2_median_relative"))
            if v.get("n_small", 0) >= MIN_SMALL_GAPS:              # too few small gaps: reported, not graded
                grades.append(_grade(v.get("small_gap_log_ratio"), "M2_small_gap_log_ratio"))
        elif v.get("n_pairs"):
            out["notes"].append(f"M2 {name}: only {v['n_pairs']} gap(s) in the window (fewer than {MIN_GAP_PAIRS}): "
                                "reported, not graded; widen --window.")
    out["metrics"]["M2"] = {"title": "gaps near E_F", **{k: v for k, v in gsets.items()}, "grade": _worst(*grades)}
    # ---- M3 / M4
    proj, unproj = projectable_channels(chans, dft_path, dft_extra)
    if not proj.all():
        out["notes"].append("No projection state for " + ", ".join(f"{el} {f}" for (el, f), ok in zip(chans, proj)
                            if not ok) + " in the DFT data (pseudopotential): M3 compares the other channels, and "
                            "their DFT weight appears as 'on no orbital' in M4.")
    out["unprojected_valence_shells"] = unproj
    dp = dft_states(fitter, dft_path, chans) if dft_path is not None else None
    m3, m4, worst = {}, {}, {}
    sets = []
    if dp is not None:
        sets.append(("path", Ctb_p, dp, kp, Etb_p, U_p, dft_path))
    else:
        out["notes"].append("The path data have no orbital projections: M3/M4 need projwfc.x (QE) or LORBIT = 11.")
    if dft_extra is not None:
        dx = dft_states(fitter, dft_extra, chans)
        if dx is not None:
            Etb_xa, Ctb_xa, U_xa = model_states(fitter, np.asarray(dft_extra["kcart"], float), chans, row_chan,
                                                vectors=True)
            sets.append(("extra", Ctb_xa, dx, np.asarray(dft_extra["kcart"], float), Etb_xa, U_xa, dft_extra))
        else:
            out["notes"].append("The off-path data have no projections ([dft.extra] projwfc): M3/M4 use the path.")
    fine = {}
    for name, Ctb, d, kc, Etb, U, raw in sets:
        st = _character_stats(Ctb, d["C"], d["E"], chans, win, d["on_model"], proj)
        mode, fch = fine_channels(fitter, raw)
        if mode and fch and st.get("n_states"):
            Ftb = model_fine_weights(fitter, U, mode, fch)
            Fd = dft_fine_weights(fitter, raw, mode, fch)
            for k in range(Ftb.shape[0]):
                Ftb[k] = _degenerate_average(Etb[k], Ftb[k])
                Fd[k] = _degenerate_average(d["E"][k], Fd[k])
            fam_of = ["spdf"[c[1]] if mode == "jmj" else fitter.FAMILY_MAP[c[1]] for c in fch]
            fproj = np.array([bool(proj[chans.index((c[0], f))]) if (c[0], f) in chans else False
                              for c, f in zip(fch, fam_of)], bool)
            Fd = Fd / np.maximum(Fd[:, :, fproj].sum(axis=2, keepdims=True), 1e-12)
            fs = _character_stats(Ftb, Fd, d["E"], [(fine_label(mode, c), "") for c in fch], win, d["on_model"], fproj)
            if fs.get("n_states"):
                fs["worst_states"] = _worst_states(fs.pop("_tvd"), fs.pop("_mask"), d["E"], kc @ np.linalg.inv(B),
                                                   int(fitter.target_indices[0]))
                for x in fs.get("channel_bias", []):
                    x["channel"] = x["channel"].strip()
                fs["resolution"] = mode
                fine[name] = fs
        if st.get("n_states"):
            worst[name] = _worst_states(st.pop("_tvd"), st.pop("_mask"), d["E"], kc @ np.linalg.inv(B),
                                        int(fitter.target_indices[0]))
        m3[name] = st
        near = _in(d["E"], win)
        if near.any():
            lacking = np.clip(d["total"] - d["on_model"], 0.0, None)      # projected, on families the model lacks
            unassigned = np.clip(1.0 - d["total"], 0.0, None)              # on no projected orbital at all
            m4[name] = {"mean_missing": float(lacking[near].mean()), "max_missing": float(lacking[near].max()),
                        "mean_unassigned": float(unassigned[near].mean()), "max_unassigned": float(unassigned[near].max()),
                        "n_states": int(near.sum())}
    if m3:
        graded = fine if fine else m3                 # graded at the finest resolution the projections allow
        sfx = "_fine" if fine else ""
        out["metrics"]["M3"] = {"title": "orbital character near E_F", **m3, "worst_states": worst, "fine": fine,
                                "graded_on": next(iter(fine.values()))["resolution"] if fine else "family",
                                "grade": _worst(*[_grade(v.get("median_tvd"), "M3_median_tvd" + sfx) for v in graded.values()],
                                                *[_grade(v.get("p90_tvd"), "M3_p90_tvd" + sfx) for v in graded.values()])}
    else:
        out["metrics"]["M3"] = {"title": "orbital character near E_F", "grade": "n/a"}
    if m4:
        out["metrics"]["M4"] = {"title": "basis completeness near E_F", **m4,
                                "grade": _worst(*[_grade(v["mean_missing"], "M4_missing") for v in m4.values()])}
    else:
        out["metrics"]["M4"] = {"title": "basis completeness near E_F", "grade": "n/a"}
    # ---- M7
    if fitter.non_orthogonal:
        cond = fitter.overlap_conditioning()
        smin = min(cond.values())
        gs = "green" if smin >= M7_SMIN[0] else "amber" if smin >= M7_SMIN[1] else "red"
        tail, used = loewdin_tail(fitter, tail_mesh)
        out["metrics"]["M7"] = {"title": "conditioning (non-orthogonal model)", "smin_path": cond["path"],
                                "smin_random": cond.get("bz"), "loewdin_tail_meV": 1e3 * tail,
                                "tail_mesh": used, "cutoff_A": float(fitter.cutoff_radius),
                                "grade": _worst(gs, _grade(1e3 * tail, "M7_tail_meV"))}
    else:
        out["metrics"]["M7"] = {"title": "conditioning", "orthogonal": True, "grade": "green"}
    m = out["metrics"]
    out["overall"] = _worst(m["M1"]["grade"], m["M2"]["grade"], m["M3"]["grade"])
    out["flags"] = [k for k in ("M4", "M7") if m[k]["grade"] in ("amber", "red")]
    limiting = [k for k in ("M1", "M2", "M3") if m[k]["grade"] == out["overall"] and out["overall"] != "green"]
    out["limited_by"] = limiting
    return out


def summary_lines(rep):
    """Human-readable lines of a report."""
    m = rep["metrics"]
    L = []
    w = rep["window_eV"]
    win = rep.get("energy_window_eV")
    if win and rep.get("window_reference") == "requested range":
        L.append(f"Range: {win[0]:+.2f} ... {win[1]:+.2f} eV (the energies where the response is to be quoted)")
    elif win and rep.get("window_reference", "E_F") != "E_F":
        L.append(f"Window: {win[0]:+.2f} ... {win[1]:+.2f} eV, {w:g} eV beyond the {rep['window_reference']}")
    a = m["M1"]
    if "unseen_rmse_near_meV" in a:
        L.append(f"M1 bands, unseen off-path k ({a['n_unseen_k']}): RMSE in the window {a['unseen_rmse_near_meV']:.1f} "
                 f"meV vs path {a['path_rmse_near_meV']:.1f} meV (x{a['ratio']:.2f}); within 1 eV "
                 f"{a['unseen_rmse_1eV_meV']:.1f} vs {a['path_rmse_1eV_meV']:.1f}   [{a['grade']}]")
    else:
        L.append(f"M1 bands: path RMSE within {w:g} eV {a['path_rmse_near_meV']:.1f} meV; no unseen off-path k-points "
                 f"[{a['grade']}]")
    b = m["M2"]
    parts = []
    for name in ("path", "unseen"):
        v = b.get(name)
        if v and v.get("n_pairs"):
            sm = (f", gaps < 50 meV ({v['n_small']}): typically off by x{np.exp(v['small_gap_log_ratio']):.2f}"
                  f" (median model/DFT x{v['small_gap_ratio_median']:.2f})"
                  if v.get("small_gap_ratio_median") is not None else "")
            sm += "" if v["n_pairs"] >= MIN_GAP_PAIRS else f" [{v['n_pairs']} gaps: not graded]"
            dl = f", {v['n_doublets_left_out']} split doublets left out" if v.get("n_doublets_left_out") else ""
            parts.append(f"{name}: RMS {v['rms_meV']:.0f} meV, median {100 * v['median_relative']:.0f}%{sm}{dl}")
    L.append("M2 gaps near E_F: " + "; ".join(parts) + f"   [{b['grade']}]")
    c = m["M3"]
    def _parts(dd):
        return [f"{n}: median {v['median_tvd']:.2f}, 90th percentile {v['p90_tvd']:.2f} ({v['n_states']} states"
                + (f", {v['n_left_out']} mostly unprojected left out" if v.get("n_left_out") else "") + ")"
                for n, v in dd.items() if isinstance(v, dict) and v.get("n_states")]
    def _bias(dd):
        top = next((v for v in dd.values() if isinstance(v, dict) and v.get("channel_bias")), None)
        return ", ".join(f"{x['channel']} {x['model_minus_dft']:+.2f}" for x in (top["channel_bias"][:3] if top else []))
    fam = {k: v for k, v in c.items() if k in ("path", "extra")}
    if _parts(fam):
        fine = c.get("fine") or {}
        res = {"jmj": "l, j, |mj|", "subgroup": "orbital groups"}.get(c.get("graded_on"), "")
        if fine:
            L.append(f"M3 orbital character by {res} (0 same, 1 none in common): " + "; ".join(_parts(fine))
                     + (f"; model - DFT: {_bias(fine)}" if _bias(fine) else "") + f"   [{c['grade']}]")
            L.append("   by element and shell (reported): " + "; ".join(_parts(fam))
                     + (f"; model - DFT: {_bias(fam)}" if _bias(fam) else ""))
        else:
            L.append(f"M3 orbital character (0 same, 1 none in common): " + "; ".join(_parts(fam))
                     + (f"; model - DFT: {_bias(fam)}" if _bias(fam) else "") + f"   [{c['grade']}]")
    else:
        L.append(f"M3 orbital character: no projections   [{c['grade']}]")
    d = m["M4"]
    parts = [f"{n}: {100 * v['mean_missing']:.1f}% (max {100 * v['max_missing']:.0f}%); on no projected orbital "
             f"{100 * v['mean_unassigned']:.1f}% (max {100 * v['max_unassigned']:.0f}%)"
             for n, v in d.items() if isinstance(v, dict) and "mean_missing" in v]
    L.append("M4 DFT weight on families the model lacks: " + ("; ".join(parts) if parts else "no projections")
             + f"   [{d['grade']}]")
    e = m["M7"]
    if e.get("orthogonal"):
        L.append("M7 orthogonal model   [green]")
    else:
        L.append(f"M7 smallest eigenvalue of S: path {e['smin_path']:.3f}, random k {e['smin_random']:.3f}; Löwdin H "
                 f"beyond {e['cutoff_A']:.1f} Å up to {e['loewdin_tail_meV']:.0f} meV   [{e['grade']}]")
    L.append(f"Overall (worst of M1-M3): {rep['overall'].upper()}"
             + (f", limited by {', '.join(rep['limited_by'])}" if rep["limited_by"] else "")
             + (f"; flags: {', '.join(rep['flags'])}" if rep["flags"] else "")
             + ". Thresholds: M2-M4 checked on Fe, Pt (AHC/SHC within 16% / 5% of first principles: green) "
               "and Mn3Ir (AHC ~2x off: red); M1 on the Fe and Pt off-path grids.")
    L += [f"Note: {n}" for n in rep["notes"]]
    return L
