"""Boltzmann transport in the relaxation-time approximation, natively on any tight-binding model: the electrical
conductivity σ, the Seebeck coefficient S and the electronic thermal conductivity κ_e, against the chemical potential
or the doping (carriers per cell or per cm³), at several temperatures.

    Σ_ab(E) = g/(V N_k) Σ_nk v_a v_b δ(E − E_nk)                      (transport distribution, v = ∂E/ħ∂k)
    L^(m)_ab(μ, T) = e² τ ∫ dE Σ_ab(E) (E − μ)^m (−∂f/∂E)
    σ = L^(0),   S = −(1/eT) σ⁻¹ L^(1),   κ_e = (1/e²T) [L^(2) − L^(1) σ⁻¹ L^(1)]

g is 2 for a spinless model and 1 for a spinful one, so a collinear magnet fitted with both spin channels (or any
spin-orbit model) sums its channels by itself. Band velocities are the diagonal of U† ∂H/∂k U; inside a degenerate
group (|ΔE| < ``degen``) the group is first rotated to diagonalise the velocity along a generic direction, so the result
does not depend on the eigenvector gauge. The δ is a histogram on a grid of spacing ``tdf_step`` (or a Gaussian of
width ``tdf_smearing``), as in BoltzWann; the Fermi window is then integrated on that grid over ±40 kT, so that the
Boltzmann tail of a μ deep in a gap is kept.

The same id and inputs as PRAYOG's BoltzWann calculator ("postw90" engine): this module is the "native" engine.
"""
from __future__ import annotations

import numpy as np

from .. import register
from ..core.calculator import Calculator, Cost, Requires, Result, seconds_per_k
from ..core.inputs import Choice, EnergyGrid, Mesh, Number, NumberList
from ..services import kspace
from ..services.occupation import spin_degeneracy
from ..services.units import HBAR_EVS, KB_EV

E_CHARGE = 1.602176634e-19            # C (also J per eV)
COMPONENTS = [("average", "average (trace / 3)"), ("xx", "xx"), ("yy", "yy"), ("zz", "zz"), ("xy", "xy"),
              ("xz", "xz"), ("yz", "yz")]
GENERIC = np.array([1.0, np.sqrt(2.0), np.sqrt(3.0)]) / np.sqrt(6.0)


def _pick(t, comp):
    """t (..., 3, 3) -> (...,)."""
    if comp == "average":
        return np.trace(t, axis1=-2, axis2=-1) / 3.0
    a, b = "xyz".index(comp[0]), "xyz".index(comp[1])
    return t[..., a, b]


def band_velocities(E, U, dH, degen=1e-4):
    """v (n_k, n_b, 3) in eV Å (= ħ v) from eigenpairs E (n_k, n_b), U (n_k, D, n_b) and dH = [∂H/∂k_a (n_k, D, D)].
    Degenerate groups are rotated to diagonalise the velocity along a generic direction (all groups of one size at
    once)."""
    V = [np.einsum("kai,kab,kbj->kij", U.conj(), d, U, optimize=True) for d in dH]   # (n_k, n_b, n_b) each
    v = np.stack([np.real(np.einsum("kii->ki", Va)) for Va in V], axis=-1)
    if degen <= 0 or E.shape[1] < 2:
        return v
    groups: dict = {}                                       # size -> [(k, start)]
    for k in range(E.shape[0]):
        cut = np.concatenate([[0], np.where(np.diff(E[k]) > degen)[0] + 1, [E.shape[1]]])
        for s, t in zip(cut[:-1], cut[1:]):
            if t - s > 1:
                groups.setdefault(int(t - s), []).append((k, int(s)))
    for size, members in groups.items():
        ks = np.array([m[0] for m in members])
        st = np.array([m[1] for m in members])
        idx = st[:, None] + np.arange(size)[None, :]                         # (n_g, size)
        blocks = [Va[ks[:, None, None], idx[:, :, None], idx[:, None, :]] for Va in V]   # (n_g, size, size)
        _, R = np.linalg.eigh(sum(GENERIC[a] * blocks[a] for a in range(3)))
        for a in range(3):
            v[ks[:, None], idx, a] = np.real(np.einsum("gji,gjl,gli->gi", R.conj(), blocks[a], R, optimize=True))
    return v


def transport_distribution(E, v, grid, step, smearing=0.0):
    """Σ̃_ab(E) = Σ_nk v_a v_b δ(E − E_nk) on ``grid`` (n_E,) -> (n_E, 3, 3), in (eV Å)² per eV (not yet divided by
    V N_k): histogram bins of width ``step`` centred on the grid, or Gaussians of width ``smearing``."""
    e = E.reshape(-1)
    vv = (v[..., :, None] * v[..., None, :]).reshape(-1, 9)
    out = np.zeros((len(grid), 9))
    if smearing > 0:
        norm = 1.0 / (np.sqrt(2 * np.pi) * smearing)
        lo, hi = grid[0] - 6 * smearing, grid[-1] + 6 * smearing
        keep = (e > lo) & (e < hi)
        e, vv = e[keep], vv[keep]
        for s in range(0, len(e), 20000):
            x = (grid[:, None] - e[None, s:s + 20000]) / smearing
            out += (np.exp(-0.5 * x * x) * norm) @ vv[s:s + 20000]
    else:
        idx = np.rint((e - grid[0]) / step).astype(np.int64)
        keep = (idx >= 0) & (idx < len(grid))
        np.add.at(out, idx[keep], vv[keep])
        out /= step
    return out.reshape(len(grid), 3, 3)


def onsager(grid, tdf, mu, T, tau_s, volume_A3, n_k, g):
    """L0 (S/m), L1 (S/m · V), L2 (S/m · V²) (n_mu, n_T, 3, 3) from the transport distribution (eV Å)²/eV."""
    v2 = (1e-10 / HBAR_EVS) ** 2                                   # (eV Å)² -> (m/s)²
    pref = E_CHARGE * tau_s * v2 * g / (volume_A3 * 1e-30 * n_k)  # σ = e τ Σ v² w / (V N_k), w in 1/eV
    dE = grid[1] - grid[0] if len(grid) > 1 else 1.0
    L = np.zeros((3, len(mu), len(T), 3, 3))
    for j, t in enumerate(T):
        kT = KB_EV * t
        for i, m in enumerate(mu):
            x = (grid - m) / kT
            w = 0.25 / kT / np.cosh(np.clip(0.5 * x, -300, 300)) ** 2 * dE          # −∂f/∂E dE
            for p in range(3):
                L[p, i, j] = pref * np.tensordot(w * (grid - m) ** p, tdf, axes=(0, 0))
    return L


def coefficients(L0, L1, L2, T):
    """σ (S/m), S (V/K), κ_e (W/m/K), K = L2/T (W/m/K), each (n_mu, n_T, 3, 3)."""
    Tm = np.asarray(T, float)[None, :, None, None]
    inv = np.linalg.pinv(L0, rcond=1e-12)
    S = -(inv @ L1) / Tm
    kappa = (L2 - L1 @ inv @ L1) / Tm
    return L0, S, kappa, L2 / Tm


def _fermi(x):
    """f(x) = 1/(e^x + 1) without loss of precision far from 0 (e^-x for large x, 1 - e^x for very negative x)."""
    x = np.asarray(x, float)
    ex = np.exp(-np.abs(x))
    return np.where(x > 0, ex / (1.0 + ex), 1.0 / (1.0 + ex))


def carrier_split(E, mu, T, g, n_k, N0, n_occ=None):
    """(net added electrons, electrons, holes) per cell, each (n_mu, n_T). With ``n_occ`` (a gapped model: the bands
    below the gap) the electrons are counted in the bands above and the holes, Σ (1 − f) = Σ f(−x), in the bands
    below, so a μ deep in the gap keeps its tiny intrinsic densities (a plain Σ f − N0 cancels to round-off,
    ~1e-15 per cell); otherwise net = g/N_k Σ f − N0 and the split is not defined (nan)."""
    out = np.zeros((3, len(mu), len(T)))
    E = np.asarray(E, float).reshape(-1, np.asarray(E).shape[-1])
    for j, t in enumerate(T):
        kT = KB_EV * t
        for i, m in enumerate(mu):
            if n_occ:
                ne = g * np.sum(_fermi((E[:, n_occ:] - m) / kT)) / n_k
                nh = g * np.sum(_fermi(-(E[:, :n_occ] - m) / kT)) / n_k
                out[:, i, j] = (ne - nh, ne, nh)
            else:
                out[:, i, j] = (g * np.sum(_fermi((E - m) / kT)) / n_k - N0, np.nan, np.nan)
    return out


def carriers(E, mu, T, g, n_k, N0, n_occ=None):
    """Added electrons per cell n(μ, T) (n_mu, n_T): see carrier_split."""
    return carrier_split(E, mu, T, g, n_k, N0, n_occ)[0]


def mu_for_doping(E, dopings, T, g, n_k, N0, lo, hi, n_occ=None):
    """μ (n_dop, n_T) giving the added electrons per cell ``dopings`` (bisection in [lo, hi] eV). Doping 0 in a gapped
    model gives the intrinsic μ (electrons = holes)."""
    out = np.zeros((len(dopings), len(T)))
    for j, t in enumerate(T):
        for i, d in enumerate(dopings):
            a, b = lo, hi
            for _ in range(80):
                m = 0.5 * (a + b)
                if carriers(E, [m], [t], g, n_k, N0, n_occ)[0, 0] < d:
                    a = m
                else:
                    b = m
            out[i, j] = 0.5 * (a + b)
    return out


@register
class BoltzmannTransport(Calculator):
    id = "boltzmann.transport"
    title = "Boltzmann transport"
    help = ("Electrical conductivity, Seebeck coefficient and electronic thermal conductivity in the constant "
            "relaxation-time approximation, against the chemical potential or the doping, at several temperatures. "
            "σ and κ_e scale with τ; S does not depend on it. Works on any model (SK fit, Wannier model, textbook).")
    formula = (r"\sigma_{ab}(\mu,T) = e^2\tau\int dE\,\Sigma_{ab}(E)\left(-\frac{\partial f}{\partial E}\right),\quad "
               r"\Sigma_{ab}(E) = \frac{g}{V N_k}\sum_{n\mathbf k} v_a v_b\,\delta(E-\varepsilon_{n\mathbf k})")
    requires = Requires(dims=(1, 2, 3))
    inputs = {
        "mesh": Mesh("k-mesh", (40, 40, 40)),
        "against": Choice("Against", "mu", [("mu", "chemical potential μ"),
                                            ("doping", "doping (carriers)")]),
        "mu": EnergyGrid("Chemical potentials μ", (-1.0, 1.0, 201)),
        "doping": NumberList("Doping (+ electrons, − holes)", (0.0,), max_len=201),
        "doping_unit": Choice("Doping unit", "cell", [("cell", "per cell"), ("cm3", "per cm³")]),
        "temperatures": NumberList("Temperatures", (300,), unit="K", min=1),
        "tau": Number("Relaxation time τ", 10.0, unit="fs", min=1e-3),
        "component": Choice("Component", "average", COMPONENTS),
        "tdf_step": Number("Transport-distribution energy step", 0.005, unit="eV", min=1e-5, advanced=True),
        "tdf_smearing": Number("Transport-distribution Gaussian width (0: histogram)", 0.0, unit="eV", min=0,
                               advanced=True),
        "degen": Number("Degeneracy threshold", 1e-4, unit="eV", min=0, advanced=True),
        "n_occupied": Number("Occupied bands (0: from the gap at E_F)", 0, integer=True, min=0, advanced=True),
    }

    def cost(self, model, p):
        D = sum(model.norbs(i) for i in range(model.n_sites))
        n = int(np.prod(kspace.effective_mesh(model, p["mesh"])))
        return Cost(n, D, n * seconds_per_k(D, 3))

    def _neutral(self, ctx, model, E, n_k, g, p):
        """(electrons per cell at neutrality, how, n_occ): g × occupied bands with n_occ when the mesh has a gap above
        them (insulator), or the count below E_F = 0 and None (metal)."""
        if p["n_occupied"]:
            n = int(p["n_occupied"])
            return g * n, "given", (n if E[:, n - 1].max() < E[:, n].min() else None)
        try:
            from ..core.select import occupied
            n = occupied(model, 0, ctx.kernel)
            return g * n, "gap at E_F", (n if n < E.shape[1] and E[:, n - 1].max() < E[:, n].min() else None)
        except ValueError:
            return g * np.sum(E < 0.0) / n_k, "metal: states below E_F = 0", None

    def run(self, ctx, model, p):
        K = ctx.kernel
        res = Result()
        nk = kspace.effective_mesh(model, p["mesh"])
        k = kspace.mesh(model, nk) @ kspace.reciprocal(model)
        n_k = len(k)
        g = spin_degeneracy(model)
        volume = abs(np.linalg.det(np.asarray(model.lattice, float)))
        T = np.asarray(sorted(set(p["temperatures"])), float)
        tau_s = p["tau"] * 1e-15

        # eigenvalues and velocities, chunked over k
        Es, vs = [], []
        chunk = max(1, int(2e7 // max(1, K.D * K.D * 16 * 5)))
        for s in range(0, n_k, chunk):
            kk = k[s:s + chunk]
            E, U = np.linalg.eigh(K.H(kk))
            dH = [K.dH(kk, a) for a in range(3)]
            Es.append(E)
            vs.append(band_velocities(E, U, dH, p["degen"]))
            ctx.progress(0.05 + 0.75 * min(1.0, (s + chunk) / n_k), f"velocities: {min(n_k, s + chunk)} of {n_k}")
            ctx.check()
        E = np.concatenate(Es)
        v = np.concatenate(vs)
        N0, how, n_occ = self._neutral(ctx, model, E, n_k, g, p)

        # chemical potentials
        if p["against"] == "mu":
            mu = np.linspace(p["mu"]["min"], p["mu"]["max"], p["mu"]["n"])
            mus = np.repeat(mu[:, None], len(T), axis=1)                       # (n_mu, n_T)
            x_vals, x_label = mu, "μ − E_F (eV)"
        else:
            dop = np.asarray(p["doping"], float)
            per_cell = dop * volume * 1e-24 if p["doping_unit"] == "cm3" else dop
            mus = mu_for_doping(E, per_cell, T, g, n_k, N0, E.min() - 1.0, E.max() + 1.0, n_occ)
            x_vals = dop
            x_label = "doping (" + ("cm⁻³" if p["doping_unit"] == "cm3" else "electrons / cell") + ", + = electrons)"
        kT_max = KB_EV * T.max()
        lo = mus.min() - 40 * kT_max - 5 * max(p["tdf_smearing"], p["tdf_step"])
        hi = mus.max() + 40 * kT_max + 5 * max(p["tdf_smearing"], p["tdf_step"])
        grid = np.arange(lo, hi + p["tdf_step"], p["tdf_step"])
        tdf = transport_distribution(E, v, grid, p["tdf_step"], p["tdf_smearing"])
        ctx.progress(0.85, "Fermi integrals")

        n_x = mus.shape[0]
        sig = np.zeros((n_x, len(T), 3, 3))
        see, kap, Kc = np.zeros_like(sig), np.zeros_like(sig), np.zeros_like(sig)
        for j, t in enumerate(T):
            L0, L1, L2 = onsager(grid, tdf, mus[:, j], [t], tau_s, volume, n_k, g)
            s_, S_, k_, K_ = coefficients(L0, L1, L2, [t])
            sig[:, j], see[:, j], kap[:, j], Kc[:, j] = s_[:, 0], S_[:, 0], k_[:, 0], K_[:, 0]
        split = np.array([[carrier_split(E, [mus[i, j]], [T[j]], g, n_k, N0, n_occ)[:, 0, 0] for j in range(len(T))]
                          for i in range(n_x)])                                    # (n_x, n_T, 3)
        ncar = split[..., 0]
        per_cm3 = ncar / (volume * 1e-24)
        elec_cm3, hole_cm3 = split[..., 1] / (volume * 1e-24), split[..., 2] / (volume * 1e-24)

        comp = p["component"]
        name = "av" if comp == "average" else comp
        sc, Sc, kc = _pick(sig, comp), _pick(see, comp) * 1e6, _pick(kap, comp)
        lab = [f"T = {t:g} K" for t in T]
        mark = {"marker_x": 0.0} if p["against"] == "mu" else {}
        res.curve(f"Electrical conductivity σ_{name} (τ = {p['tau']:g} fs)", x_vals, x_label,
                  [(l_, sc[:, j]) for j, l_ in enumerate(lab)], "S/m", **mark)
        res.curve(f"Seebeck coefficient S_{name}", x_vals, x_label, [(l_, Sc[:, j]) for j, l_ in enumerate(lab)],
                  "μV/K", **mark)
        res.curve(f"Electronic thermal conductivity κ_e,{name} (τ = {p['tau']:g} fs)", x_vals, x_label,
                  [(l_, kc[:, j]) for j, l_ in enumerate(lab)], "W/(m·K)", **mark)
        res.curve(f"Power factor S²σ ({name})", x_vals, x_label,
                  [(l_, (Sc[:, j] * 1e-6) ** 2 * sc[:, j] * 1e6) for j, l_ in enumerate(lab)], "μW/(m·K²)", **mark)
        if p["against"] == "mu":
            res.curve("Carriers", x_vals, x_label, [(l_, per_cm3[:, j]) for j, l_ in enumerate(lab)],
                      "added electrons / cm³ (− = holes)", **mark)
        else:
            res.curve("Chemical potential", x_vals, x_label, [(l_, mus[:, j]) for j, l_ in enumerate(lab)],
                      "μ − E_F (eV)")
        i0 = int(np.argmin(np.abs(x_vals)))
        res.table("At " + ("μ = E_F" if p["against"] == "mu" else f"doping {x_vals[i0]:g}"),
                  ["T (K)", "μ (eV)", "σ (S/m)", "S (μV/K)", "κ_e (W/m/K)", "carriers (cm⁻³)", "electrons (cm⁻³)",
                   "holes (cm⁻³)"],
                  [[float(t), float(mus[i0, j]), float(sc[i0, j]), float(Sc[i0, j]), float(kc[i0, j]),
                    float(per_cm3[i0, j]), float(elec_cm3[i0, j]), float(hole_cm3[i0, j])] for j, t in enumerate(T)])
        res.summary = [("k-mesh", f"{nk[0]}×{nk[1]}×{nk[2]} ({n_k} points), τ = {p['tau']:g} fs"),
                       ("temperatures", ", ".join(f"{t:g}" for t in T) + " K"),
                       ("neutral electrons per cell", f"{N0:g} ({how})"),
                       (f"σ_{name} at {lab[-1]}", f"{sc[i0, -1]:.4g} S/m"),
                       (f"S_{name} at {lab[-1]}", f"{Sc[i0, -1]:.4g} μV/K")]
        res.notes.append("Constant relaxation time τ: σ and κ_e are proportional to τ, S is independent of it. "
                         "Band (Bloch) transport only: hopping and polaron conduction are not included.")
        if p["against"] == "doping":
            res.notes.append("Rigid band: the doping only moves μ; the bands are those of the model.")
        res.data = {"x": x_vals, "mu": mus, "temperatures": T, "sigma": sig, "seebeck": see, "kappa_e": kap,
                    "K": Kc, "carriers_per_cell": ncar, "carriers_per_cm3": per_cm3,
                    "electrons_per_cm3": elec_cm3, "holes_per_cm3": hole_cm3, "tdf_grid": grid,
                    "tdf": tdf * g / (volume * n_k), "neutral_electrons": N0}
        return res
