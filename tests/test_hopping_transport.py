"""Hopping transport (boltzmann.hopping): the resistor network against closed forms (ordered cubic lattice with
Miller–Abrahams and Marcus rates, a disordered ring = conductances in series), Heikes' Seebeck, localised Γ states
of a supercell equal to the atomic levels, and the fits."""
import numpy as np
import pytest

from skfitter import properties as P
from skfitter.model import textbook
from skfitter.model.model import TBModel
from skfitter.properties.services.units import HBAR_EVS, KB_EV

Q = 1.602176634e-19
T_, A_ = 0.05, 3.0


def _run(model, **p):
    d = P.run(model, "boltzmann.hopping", p)["data"]
    return {k: np.asarray(v) if isinstance(v, list) else v for k, v in d.items()}


def _G(c, w, T, g=2):
    return g * Q * c * (1 - c) * w / (KB_EV * T)


@pytest.fixture(scope="module")
def cubic():
    return textbook.cubic_s(t=T_, a=A_)


def test_ordered_cubic_miller_abrahams(cubic):
    d = _run(cubic, rates="miller_abrahams", nu0=1e12, xi=2.0, r_max=3.5, carriers=[0.3], temperatures=[300.0])
    s = d["sigma"][0, 0]
    expect = _G(0.3, 1e12 * np.exp(-2 * A_ / 2.0), 300.0) / (A_ * 1e-10)
    assert s[0, 0] == pytest.approx(expect, rel=1e-6)
    assert np.allclose(np.diag(s), s[0, 0], rtol=1e-9) and abs(s[0, 1]) < 1e-9 * s[0, 0]
    assert d["pairs"] == 3


def test_ordered_cubic_marcus_and_heikes(cubic):
    lam, T = 0.4, 400.0
    d = _run(cubic, rates="marcus", reorganisation=lam, r_max=3.5, carriers=[0.2], temperatures=[T])
    kT = KB_EV * T
    w = 2 * np.pi / HBAR_EVS * T_ ** 2 / np.sqrt(4 * np.pi * lam * kT) * np.exp(-lam / (4 * kT))
    assert d["sigma"][0, 0, 0, 0] == pytest.approx(_G(0.2, w, T) / (A_ * 1e-10), rel=1e-6)
    heikes = -(KB_EV) * np.log((1 - 0.2) / 0.2)                              # V/K, electrons
    assert d["seebeck"][0, 0] == pytest.approx(heikes, rel=1e-6)


def _ring(eps, a=3.0, t=0.05):
    n = len(eps)
    hops = {(i, (i + 1) % n, (1 if i == n - 1 else 0, 0, 0)): np.array([[-t]], complex) for i in range(n)}
    return TBModel(lattice=np.diag([n * a, 30.0, 30.0]), species=["X"] * n,
                   frac_coords=[[i / n, 0, 0] for i in range(n)], site_orbitals=[["s"]] * n,
                   onsite=[np.array([[e]], complex) for e in eps], hoppings=hops, orbital_l=[[0]] * n)


def test_disordered_ring_is_conductances_in_series():
    rng = np.random.default_rng(3)
    eps = rng.uniform(-0.1, 0.1, 7)
    m = _ring(eps)
    T, mu, lam = 300.0, 0.02, 0.3
    d = _run(m, rates="marcus", reorganisation=lam, r_max=3.5, against="mu", mu={"min": mu, "max": mu, "n": 1},
             temperatures=[T])
    kT = KB_EV * T
    f = 1 / (1 + np.exp((eps - mu) / kT))
    G = []
    for i in range(7):
        j = (i + 1) % 7
        w = 2 * np.pi / HBAR_EVS * 0.05 ** 2 / np.sqrt(4 * np.pi * lam * kT) * np.exp(-(eps[j] - eps[i] + lam) ** 2
                                                                                       / (4 * lam * kT))
        G.append(2 * Q * f[i] * (1 - f[j]) * w / kT)
    expect = 7 * 3.0 / (30.0 * 30.0 * 1e-10 * np.sum(1 / np.array(G)))
    assert d["sigma"][0, 0, 0, 0] == pytest.approx(expect, rel=1e-6)
    assert abs(d["sigma"][0, 0, 1, 1]) < 1e-12 * expect


def test_states_mode_localises_to_the_atoms(cubic):
    sc = cubic.supercell(np.eye(3, dtype=int) * 3)
    p = dict(rates="marcus", reorganisation=0.4, r_max=3.5, carriers=[0.3], temperatures=[300.0])
    lev = _run(cubic, **p)
    st = _run(sc, sites="states", e_min=-1.0, e_max=1.0, **p)
    assert len(st["site_energies"]) == 27
    assert np.allclose(st["site_energies"], 0.0, atol=1e-8)
    assert st["sigma"][0, 0, 0, 0] == pytest.approx(lev["sigma"][0, 0, 0, 0], rel=1e-5)


def test_activation_energy_of_marcus(cubic):
    lam = 0.6
    r = P.run(cubic, "boltzmann.hopping", dict(rates="marcus", reorganisation=lam, r_max=3.5, carriers=[0.5],
                                               temperatures=[250, 300, 350, 400, 450]))
    tab = [v for v in r["views"] if v.get("type") == "table"][0]
    ea_sigT = tab["rows"][0][5]
    assert ea_sigT == pytest.approx(lam / 4, rel=0.15)                      # σT ∝ T^-1/2 e^(-λ/4kT)
