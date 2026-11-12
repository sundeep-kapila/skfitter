"""Hopping transport: conductivity of carriers that hop between localised states (defect levels, small polarons),
from the tight-binding model's site energies and transfer integrals.

Sites (input ``sites``):
  levels  each atom's on-site levels (eigenvalues of its on-site block) inside the energy window; the transfer
          integral between level a of atom i and level b of atom j in cell R is J = u_aᴴ H_ij(R) u_b.
  states  the model's Γ-point eigenstates inside the window (a supercell: defect or in-gap states), localised by
          Pipek–Mezey (per spin channel when the spin is a basis label); J = ⟨φ_a|H(Γ)|φ_b⟩ on the closest image.

Rates for a hop i → j with ΔE = ε_j − ε_i:
  marcus            w = (2π/ħ) |J|² (4πλkT)^(-1/2) exp[-(ΔE + λ)² / 4λkT]       (non-adiabatic small polaron)
  miller_abrahams   w = ν₀ exp(-2r/ξ) min(1, exp(-ΔE/kT))                        (J not used; pairs within r_max)

Linear response (Miller–Abrahams resistor network, exact for the master equation at low field with Fermi
statistics): G_ij = g e f_i (1 - f_j) w_ij / kT (symmetric by detailed balance). A field E in a periodic cell drives
I_ij = G_ij (E·d_ij + φ_i - φ_j); Kirchhoff's law fixes the periodic potentials φ and the current density
J = (1/V) Σ_bonds I_ij d_ij gives σ_ab = J_a / E_b (percolation included).
Seebeck: transport-energy estimate S = -(E_tr - μ)/eT, E_tr the conductance-weighted hop energy (Heikes' formula for
one level).
"""
from __future__ import annotations

import numpy as np

from .. import register
from ..core.calculator import Calculator, Cost, Requires, Result
from ..core.inputs import Choice, EnergyGrid, Number, NumberList
from ..services.occupation import spin_degeneracy
from ..services.units import HBAR_EVS, KB_EV
from .transport import COMPONENTS, E_CHARGE, _pick


# -- sites ---------------------------------------------------------------------------------------------------------
def _log_f(x):
    """log f and log (1 - f) of the Fermi function at x = (ε - μ)/kT."""
    return -np.logaddexp(0.0, x), -np.logaddexp(0.0, -x)


def level_sites(model, kernel, e_min, e_max):
    """Atomic on-site levels in [e_min, e_max]: (energies, positions (Å), (site, vector) per level)."""
    if kernel.non_orthogonal:
        raise ValueError("sites = 'levels' needs an orthogonal model (use sites = 'states')")
    o = kernel.offsets
    i0 = int(np.flatnonzero((kernel.R == 0).all(axis=1))[0])
    eps, pos, ref = [], [], []
    cart = np.asarray(model.cart_coords, float)
    for s in range(model.n_sites):
        h = kernel.HR[i0][o[s]:o[s + 1], o[s]:o[s + 1]]
        w, U = np.linalg.eigh(0.5 * (h + h.conj().T))
        for a in np.flatnonzero((w >= e_min) & (w <= e_max)):
            eps.append(w[a]); pos.append(cart[s]); ref.append((s, U[:, a]))
    return np.array(eps, float), np.array(pos, float).reshape(-1, 3), ref


def _pipek_mezey(C, atom_of, n_atoms, sweeps=200, tol=1e-10):
    """Real orbitals C (D, N) rotated to maximise Σ_A Σ_a Q_A(aa)², Q_A(ab) = Σ_{μ∈A} C_μa C_μb."""
    C = C.copy()
    N = C.shape[1]
    if N < 2:
        return C
    P = np.zeros((n_atoms, C.shape[0]))
    P[atom_of, np.arange(C.shape[0])] = 1.0
    for _ in range(sweeps):
        change = 0.0
        for s in range(N - 1):
            for t in range(s + 1, N):
                qss, qtt, qst = P @ (C[:, s] ** 2), P @ (C[:, t] ** 2), P @ (C[:, s] * C[:, t])
                A = np.sum(qst ** 2 - 0.25 * (qss - qtt) ** 2)
                B = np.sum(qst * (qss - qtt))
                if np.hypot(A, B) < 1e-14:
                    continue
                th = 0.25 * np.arctan2(B, -A)
                if abs(th) < 1e-12:
                    continue
                c, sn = np.cos(th), np.sin(th)
                cs, ct = C[:, s].copy(), C[:, t].copy()
                C[:, s], C[:, t] = c * cs + sn * ct, -sn * cs + c * ct
                change = max(change, abs(th))
        if change < tol:
            break
    return C


def state_sites(model, kernel, e_min, e_max):
    """Γ-point eigenstates in [e_min, e_max], localised: (energies, centroids, Γ Hamiltonian in the localised basis,
    their atom weights)."""
    H = kernel.H(np.zeros((1, 3)))[0]
    if np.abs(H.imag).max() > 1e-8 * max(1.0, np.abs(H).max()):
        raise ValueError("sites = 'states' needs a real H(Γ) (no spin-orbit coupling)")
    H = H.real
    E, U = np.linalg.eigh(H)
    sel = np.flatnonzero((E >= e_min) & (E <= e_max))
    atom_of = kernel.site_of
    spin = None
    if model.spinful and model.spin_matrices is None:
        spin = np.concatenate([[x["spin"] for x in model.orbital_info(i)] for i in range(model.n_sites)])
    groups = [sel]
    if spin is not None and None not in set(spin):
        up = (spin == "up").astype(float)
        wu = (U[:, sel] ** 2 * up[:, None]).sum(axis=0)
        groups = [sel[wu > 0.5], sel[wu <= 0.5]]
    cols = []
    for g in groups:
        if len(g):
            cols.append(_pipek_mezey(U[:, g], atom_of, model.n_sites))
    C = np.concatenate(cols, axis=1) if cols else np.zeros((H.shape[0], 0))
    Hs = C.T @ H @ C
    W = np.zeros((model.n_sites, C.shape[1]))
    np.add.at(W, atom_of, C ** 2)
    cart = np.asarray(model.cart_coords, float)
    L = np.asarray(model.lattice, float)
    inv = np.linalg.inv(L)
    pos = []
    for a in range(C.shape[1]):
        r0 = cart[int(np.argmax(W[:, a]))]
        df = (cart - r0) @ inv
        df -= np.rint(df)
        pos.append(r0 + (W[:, a] / W[:, a].sum()) @ (df @ L))
    return np.diag(Hs).copy(), np.array(pos).reshape(-1, 3), Hs, W


def pairs(pos, lattice, r_max):
    """(i, j, d) with |d| ≤ r_max, d = pos_j + n·L - pos_i over the cells n; each pair once (i < j, or i = j with the
    first non-zero component of n positive)."""
    L = np.asarray(lattice, float)
    h = abs(np.linalg.det(L)) / np.linalg.norm(np.cross(L[[1, 2, 0]], L[[2, 0, 1]]), axis=1)
    reach = [int(np.ceil(r_max / x)) + 1 for x in h]
    I, J, D = [], [], []
    iu = np.triu_indices(len(pos), 1)
    for n in np.ndindex(*(2 * r + 1 for r in reach)):
        n = np.array(n) - reach
        d = pos[None, :, :] + n @ L - pos[:, None, :]
        r = np.linalg.norm(d, axis=2)
        m = np.zeros(r.shape, bool)
        m[iu] = True
        first = n[np.flatnonzero(n)[0]] if n.any() else 0
        if first > 0:
            np.fill_diagonal(m, True)
        m &= (r <= r_max) & (r > 1e-6)
        ii, jj = np.nonzero(m)
        I.append(ii); J.append(jj); D.append(d[ii, jj])
    return np.concatenate(I).astype(int), np.concatenate(J).astype(int), np.concatenate(D).reshape(-1, 3)


# -- rates and the network -----------------------------------------------------------------------------------------
def log_rates(dE, kT, kind, J=None, lam=0.5, nu0=1e13, xi=2.0, r=None):
    """log w (1/s) for hops with energy change dE (eV)."""
    if kind == "marcus":
        with np.errstate(divide="ignore"):
            return (np.log(2 * np.pi / HBAR_EVS) + 2 * np.log(np.abs(J)) - 0.5 * np.log(4 * np.pi * lam * kT)
                    - (dE + lam) ** 2 / (4 * lam * kT))
    return np.log(nu0) - 2 * r / xi - np.maximum(dE, 0.0) / kT


def network_sigma(eps, I, J, D, logw_ij, mu, kT, volume_A3, g, weight=None):
    """σ (3, 3) in S/m and the conductance-weighted hop energy (eV) of the hopping network at μ, kT.
    logw_ij: log rate of the hop I → J. weight: per-bond energy for the transport energy (default mean)."""
    x = (eps - mu) / kT
    lf, l1f = _log_f(x)
    lG = np.log(g * E_CHARGE / kT) + lf[I] + l1f[J] + logw_ij                 # G = g e f(1-f) w / kT[eV]  (S)
    G = np.exp(lG)
    G = np.where(np.isfinite(G), G, 0.0)
    n = len(eps)
    dm = D * 1e-10                                                                          # m
    keep = G > 0
    if not keep.any():
        return np.zeros((3, 3)), float("nan")
    Ik, Jk, Gk, dk = I[keep], J[keep], G[keep], dm[keep]
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    off = Ik != Jk
    rows = np.concatenate([Ik[off], Jk[off], Ik[off], Jk[off]])
    cols = np.concatenate([Ik[off], Jk[off], Jk[off], Ik[off]])
    vals = np.concatenate([Gk[off], Gk[off], -Gk[off], -Gk[off]])
    Lap = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    diag = Lap.diagonal()
    reg = 1e-10 * np.where(diag > 0, diag, 1.0)
    Lap = Lap + coo_matrix((reg, (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    sig = np.zeros((3, 3))
    for b in range(3):
        rhs = np.zeros(n)
        np.add.at(rhs, Ik[off], -Gk[off] * dk[off, b])
        np.add.at(rhs, Jk[off], Gk[off] * dk[off, b])
        phi = spsolve(Lap.tocsc(), rhs) if n > 1 else np.zeros(n)
        cur = Gk * (dk[:, b] + phi[Ik] - phi[Jk])
        sig[:, b] = (cur[:, None] * dk).sum(axis=0) / (volume_A3 * 1e-30)
    ebar = 0.5 * (eps[Ik] + eps[Jk]) if weight is None else weight[keep]
    return sig, float((Gk * ebar).sum() / Gk.sum())


def mu_for_carriers(eps, n_target, kT, g):
    """μ with g Σ f(ε - μ) = n_target (electrons per cell in the hopping states)."""
    lo, hi = eps.min() - 50 * kT - 1.0, eps.max() + 50 * kT + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        n = g * np.exp(_log_f((eps - mid) / kT)[0]).sum()
        lo, hi = (mid, hi) if n < n_target else (lo, mid)
    return 0.5 * (lo + hi)


def _fit(x, y):
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    A = np.vstack([x[ok], np.ones(ok.sum())]).T
    (a, b), res, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    ss = ((y[ok] - y[ok].mean()) ** 2).sum()
    return float(a), float(1 - (res[0] / ss if len(res) and ss > 0 else 0.0))


@register
class HoppingTransport(Calculator):
    id = "boltzmann.hopping"
    title = "Hopping transport"
    help = ("Conductivity of carriers hopping between localised states (defect levels, small polarons): site energies "
            "and transfer integrals from the model, Marcus or Miller–Abrahams rates, solved as a resistor network "
            "(exact low-field master equation, percolation included). Gives σ(T), the activation energy, Mott "
            "variable-range-hopping fit and a Seebeck estimate. For band-like carriers use Boltzmann transport.")
    formula = (r"w_{ij} = \frac{2\pi}{\hbar}|J_{ij}|^2\frac{1}{\sqrt{4\pi\lambda k T}}"
               r"e^{-(\Delta E_{ij}+\lambda)^2/4\lambda kT},\quad G_{ij} = \frac{e^2}{kT} f_i(1-f_j)\,w_{ij}")
    requires = Requires(dims=(1, 2, 3))
    inputs = {
        "sites": Choice("Hopping sites", "levels", [("levels", "atomic on-site levels in the window"),
                                                    ("states", "localised Γ eigenstates in the window (supercell)")]),
        "e_min": Number("Window from", -1.0, unit="eV"),
        "e_max": Number("Window to", 1.0, unit="eV"),
        "rates": Choice("Hopping rate", "marcus", [("marcus", "Marcus (small polaron, uses J)"),
                                                   ("miller_abrahams", "Miller–Abrahams (ν₀, ξ)")]),
        "reorganisation": Number("Reorganisation energy λ (Marcus)", 0.5, unit="eV", min=1e-4),
        "nu0": Number("Attempt frequency ν₀ (Miller–Abrahams)", 1e13, unit="1/s", min=0),
        "xi": Number("Localisation length ξ (Miller–Abrahams)", 2.0, unit="Å", min=1e-3),
        "r_max": Number("Largest hop distance", 6.0, unit="Å", min=0.1),
        "against": Choice("Against", "carriers", [("carriers", "carriers in the hopping states"),
                                                  ("mu", "chemical potential μ")]),
        "carriers": NumberList("Carriers (electrons in the hopping states)", (0.5,), max_len=101),
        "carriers_unit": Choice("Carriers unit", "fraction", [("fraction", "fraction of the states filled"),
                                                              ("cell", "per cell"), ("cm3", "per cm³")]),
        "mu": EnergyGrid("Chemical potentials μ", (-0.5, 0.5, 51)),
        "temperatures": NumberList("Temperatures", (200, 300, 400, 500, 600), unit="K", min=1),
        "component": Choice("Component", "average", COMPONENTS),
        "j_min": Number("Smallest transfer integral kept (Marcus)", 1e-5, unit="eV", min=0, advanced=True),
        "max_sites": Number("Largest number of sites", 4000, integer=True, min=1, advanced=True),
    }

    def cost(self, model, p):
        D = sum(model.norbs(i) for i in range(model.n_sites))
        return Cost(1, D, 1e-6 * D ** 3 + 0.5)

    def run(self, ctx, model, p):
        K = ctx.kernel
        res = Result()
        g = spin_degeneracy(model)
        L = np.asarray(model.lattice, float)
        volume = abs(np.linalg.det(L))
        T = np.asarray(sorted(set(p["temperatures"])), float)
        kind = p["rates"]
        ctx.progress(0.05, "sites")
        if p["sites"] == "levels":
            eps, pos, ref = level_sites(model, K, p["e_min"], p["e_max"])
        else:
            eps, pos, Hs, W = state_sites(model, K, p["e_min"], p["e_max"])
        n = len(eps)
        if n == 0:
            raise ValueError(f"no hopping states between {p['e_min']} and {p['e_max']} eV")
        if n > p["max_sites"]:
            raise ValueError(f"{n} hopping states: more than max_sites = {p['max_sites']} (narrow the window)")
        I, J, D = pairs(pos, L, p["r_max"])
        r = np.linalg.norm(D, axis=1)
        if p["sites"] == "levels":
            Rmap = {tuple(x): k for k, x in enumerate(K.R)}
            inv = np.linalg.inv(L)
            cart = np.asarray(model.cart_coords, float)
            o = K.offsets
            Jt = np.zeros(len(I), complex)
            for b, (i, j) in enumerate(zip(I, J)):
                si, ui = ref[i]
                sj, uj = ref[j]
                Rv = tuple(int(x) for x in np.rint((cart[si] + D[b] - cart[sj]) @ inv))
                k = Rmap.get(Rv)
                if k is not None:
                    Jt[b] = ui.conj() @ K.HR[k][o[si]:o[si + 1], o[sj]:o[sj + 1]] @ uj
            Jt = np.abs(Jt)
        else:
            Jt = np.abs(Hs[I, J])
            # only the closest image of a pair carries the Γ coupling
            key = I * n + J
            order = np.lexsort((r, key))
            first = np.ones(len(order), bool)
            first[1:] = key[order][1:] != key[order][:-1]
            mask = np.zeros(len(I), bool)
            mask[order[first]] = True
            Jt = np.where(mask, Jt, 0.0)
        if kind == "marcus":
            keep = Jt >= max(p["j_min"], 1e-300)
            I, J, D, r, Jt = I[keep], J[keep], D[keep], r[keep], Jt[keep]
        if len(I) == 0:
            raise ValueError("no hops: raise r_max, lower j_min or widen the window")
        dE = eps[J] - eps[I]
        # one bond per pair: G_ij = g e f_i (1 - f_j) w_ij / kT equals G_ji (detailed balance)
        wtr = None if kind == "marcus" else np.maximum(eps[I], eps[J])

        if p["against"] == "mu":
            xs = np.linspace(p["mu"]["min"], p["mu"]["max"], p["mu"]["n"])
            x_label, n_cell = "μ − E_F (eV)", None
        else:
            xs = np.asarray(p["carriers"], float)
            unit = p["carriers_unit"]
            n_cell = xs * g * n if unit == "fraction" else (xs * volume * 1e-24 if unit == "cm3" else xs)
            if np.any(n_cell < 0) or np.any(n_cell > g * n):
                raise ValueError(f"carriers must lie between 0 and {g * n} electrons per cell (all states filled)")
            x_label = {"fraction": "filling of the hopping states", "cell": "electrons per cell",
                       "cm3": "electrons per cm³"}[unit]
        nx = len(xs)
        sig = np.zeros((nx, len(T), 3, 3))
        see = np.full((nx, len(T)), np.nan)
        mus = np.zeros((nx, len(T)))
        filled = np.zeros((nx, len(T)))
        for j, t in enumerate(T):
            kT = KB_EV * t
            lw = log_rates(dE, kT, kind, J=Jt, lam=p["reorganisation"], nu0=p["nu0"], xi=p["xi"], r=r)
            for i in range(nx):
                mu = xs[i] if n_cell is None else mu_for_carriers(eps, n_cell[i], kT, g)
                mus[i, j] = mu
                filled[i, j] = g * np.exp(_log_f((eps - mu) / kT)[0]).sum()
                s_, etr = network_sigma(eps, I, J, D, lw, mu, kT, volume, g, wtr)
                sig[i, j] = 0.5 * (s_ + s_.T)
                see[i, j] = -(etr - mu) / t
            ctx.progress(0.1 + 0.85 * (j + 1) / len(T), f"T = {t:g} K")
            ctx.check()

        comp = p["component"]
        name = "av" if comp == "average" else comp
        sc = _pick(sig, comp)
        lab = [f"T = {t:g} K" for t in T]
        res.curve(f"Hopping conductivity σ_{name}", xs, x_label, [(l_, sc[:, j]) for j, l_ in enumerate(lab)], "S/m")
        res.curve("Seebeck coefficient (transport-energy estimate)", xs, x_label,
                  [(l_, 1e6 * see[:, j]) for j, l_ in enumerate(lab)], "μV/K")
        pick = np.unique(np.linspace(0, nx - 1, min(nx, 6)).round().astype(int))
        with np.errstate(divide="ignore"):
            res.curve("Arrhenius plot", 1000.0 / T, "1000 / T (1/K)",
                      [(f"x = {xs[i]:g}", np.log10(np.maximum(sc[i], 1e-300))) for i in pick], "log10 σ (S/m)")
        holes = g * n - filled
        rows = []
        for i in range(nx):
            with np.errstate(divide="ignore"):
                lns = np.log(sc[i])
            ea, r2a = _fit(-1.0 / (KB_EV * T), lns)
            eat, _ = _fit(-1.0 / (KB_EV * T), lns + np.log(T))
            slope, r2v = _fit(T ** -0.25, lns)
            T0 = slope ** 4 if np.isfinite(slope) and slope < 0 else float("nan")
            nc = min(filled[i, -1], holes[i, -1]) / (volume * 1e-24)
            mob = sc[i, -1] / (E_CHARGE * nc * 1e6) * 1e4 if nc > 0 else float("nan")
            rows.append([float(xs[i]), float(mus[i, -1]), float(sc[i, -1]), ea, r2a, eat, T0, r2v, mob])
        res.table(f"Activation (fits over {T.min():g}–{T.max():g} K; σ, μ and mobility at {T.max():g} K)",
                  ["x", "μ (eV)", "σ (S/m)", "E_a from σ (eV)", "R² (Arrhenius)", "E_a from σT (eV)",
                   "Mott T₀ (K)", "R² (T^-1/4)", "mobility (cm²/Vs)"], rows)
        Jm = np.median(Jt) if kind == "marcus" else float("nan")
        res.summary = [("hopping states", f"{n} per cell ({p['sites']}), {eps.min():.3f} … {eps.max():.3f} eV"),
                       ("pairs", f"{len(I)} within {p['r_max']:g} Å" +
                        (f", median |J| {1e3 * Jm:.3g} meV" if kind == "marcus" else "")),
                       ("rates", "Marcus, λ = %g eV" % p["reorganisation"] if kind == "marcus" else
                        "Miller–Abrahams, ν₀ = %g /s, ξ = %g Å" % (p["nu0"], p["xi"])),
                       (f"σ_{name} at {lab[-1]}, x = {xs[0]:g}", f"{sc[0, -1]:.4g} S/m")]
        res.notes.append("Non-interacting carriers on fixed localised states (no Coulomb correlation between them), "
                         "low-field linear response. Marcus rates are the non-adiabatic limit (|J| ≪ λ).")
        if p["sites"] == "states":
            res.notes.append("States mode: the Γ coupling of two states is put on their closest image; use a supercell "
                             "large enough that each pair has one close image.")
        res.data = {"x": xs, "mu": mus, "temperatures": T, "sigma": sig, "seebeck": see,
                    "electrons_in_states": filled, "site_energies": eps, "site_positions": pos,
                    "pairs": int(len(I)), "transfer_integrals": Jt if kind == "marcus" else None}
        return res
