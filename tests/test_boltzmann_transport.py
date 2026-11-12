"""Boltzmann transport (skfitter.properties, boltzmann.transport): units and signs against exact sums and the
analytic non-degenerate parabolic band, spin channels, the doping axis and the Wiedemann-Franz law."""
import numpy as np
import pytest

from skfitter import properties as P
from skfitter.model import textbook
from skfitter.model.modifiers import apply
from skfitter.properties.services.units import HBAR_EVS, KB_EV

T_, A_ = 0.5, 3.0                      # hopping (eV), lattice constant (Å) of the simple cubic s band
Q = 1.602176634e-19


def _run(model, **p):
    d = P.run(model, "boltzmann.transport", p)["data"]
    return {k: np.asarray(v) if isinstance(v, list) else v for k, v in d.items()}


def _exact(mu, T, nk=60, tau_fs=10.0):
    """σ_xx and S_xx of E = -2t Σ cos(k a) summed exactly over the same Γ-centred mesh (spinless, g = 2)."""
    f = np.arange(nk) / nk
    k = 2 * np.pi / A_ * np.stack(np.meshgrid(f, f, f, indexing="ij"), -1).reshape(-1, 3)
    E = -2 * T_ * np.cos(k * A_).sum(1)
    vx = 2 * T_ * A_ * np.sin(k[:, 0] * A_)
    kT = KB_EV * T
    w = 0.25 / kT / np.cosh(0.5 * (E - mu) / kT) ** 2
    pref = Q * tau_fs * 1e-15 * (1e-10 / HBAR_EVS) ** 2 * 2 / (A_ ** 3 * 1e-30 * len(E))
    L0, L1 = pref * np.sum(vx ** 2 * w), pref * np.sum(vx ** 2 * w * (E - mu))
    return L0, -L1 / L0 / T


@pytest.fixture(scope="module")
def cubic():
    return textbook.cubic_s(t=T_, a=A_)


def test_registered():
    ids = [c.id for c in P.calculators("boltzmann")]
    assert set(ids) == {"boltzmann.transport", "boltzmann.hopping"}
    assert any(f["id"] == "boltzmann" and f["installed"] for f in P.families())


def test_exact_sum_and_parabolic_limit(cubic):
    T, mu = 600.0, -6 * T_ - 0.25                       # μ 0.25 eV below the band bottom: non-degenerate electrons
    d = _run(cubic, mesh=[60, 60, 60], mu={"min": mu, "max": mu, "n": 1}, temperatures=[T], tau=10,
             tdf_step=0.0005)
    sig, S = d["sigma"][0, 0], d["seebeck"][0, 0]
    sx, Sx = _exact(mu, T)
    assert sig[0, 0] == pytest.approx(sx, rel=2e-3)
    assert S[0, 0] == pytest.approx(Sx, rel=2e-3)
    assert np.allclose(np.diag(sig), sig[0, 0], rtol=1e-6)           # cubic: isotropic
    eta = (mu + 6 * T_) / (KB_EV * T)
    assert S[0, 0] * 1e6 == pytest.approx(-KB_EV * (2.5 - eta) * 1e6, rel=0.02)   # n-type: S < 0, (5/2 - η) k/e
    assert S[0, 0] < 0


def test_holes_positive_seebeck(cubic):
    mu = 6 * T_ + 0.25                                   # above the band top: non-degenerate holes
    d = _run(cubic, mesh=[40, 40, 40], mu={"min": mu, "max": mu, "n": 1}, temperatures=[600])
    assert d["seebeck"][0, 0, 0, 0] > 0


def test_spin_channels_sum(cubic):
    p = dict(mesh=[24, 24, 24], mu={"min": -3.3, "max": -2.5, "n": 5}, temperatures=[300, 600])
    a = _run(cubic, **p)
    b = _run(apply(cubic, [{"kind": "spinful"}]), **p)                 # degenerate spin pairs, g = 1
    assert np.allclose(a["sigma"], b["sigma"], rtol=1e-8)
    assert np.allclose(a["seebeck"], b["seebeck"], rtol=1e-8, atol=1e-12)


def test_doping_axis(cubic):
    d = _run(cubic, mesh=[24, 24, 24], against="doping", doping=[-0.02, 0.0, 0.02], temperatures=[300, 600])
    assert np.allclose(d["carriers_per_cell"], np.array([[-0.02] * 2, [0.0] * 2, [0.02] * 2]), atol=1e-8)
    v = A_ ** 3 * 1e-24
    d = _run(cubic, mesh=[24, 24, 24], against="doping", doping=[1e20], doping_unit="cm3", temperatures=[300])
    assert d["carriers_per_cm3"][0, 0] == pytest.approx(1e20, rel=1e-6)
    assert d["carriers_per_cell"][0, 0] == pytest.approx(1e20 * v, rel=1e-6)


def test_wiedemann_franz(cubic):
    """A degenerate metal (μ inside the band, kT << bandwidth): κ_e / (σ T) → π²/3 (k/e)² = 2.44e-8 W Ω / K²
    (the residue is the mesh: 0.96 at 60³, 0.994 at 80³)."""
    d = _run(cubic, mesh=[80, 80, 80], mu={"min": -1.0, "max": -1.0, "n": 1}, temperatures=[300], tdf_step=0.002)
    L = d["kappa_e"][0, 0, 0, 0] / (d["sigma"][0, 0, 0, 0] * 300.0)
    assert L == pytest.approx(np.pi ** 2 / 3 * KB_EV ** 2, rel=0.02)


def test_unknown_input(cubic):
    with pytest.raises(ValueError):
        P.run(cubic, "boltzmann.transport", {"tau_fs": 5})


def test_intrinsic_mu_in_a_gap():
    """A gapped two-band toy (mirror-symmetric bands): at zero doping μ sits mid-gap with electrons = holes, even when
    both are ~1e-25 per cell (a plain Σ f − N0 would leave μ anywhere in the gap); heavier holes push μ up."""
    from skfitter.properties.boltzmann.transport import carrier_split, mu_for_doping
    x = np.linspace(-1, 1, 400)
    lo, hi = -1.5 - 0.3 * x ** 2, 1.5 + 0.3 * x ** 2                 # gap 3 eV, same curvature
    E = np.stack([lo, hi], axis=1)
    mu = mu_for_doping(E, [0.0], [300.0], 2, len(x), 2.0, -4.0, 4.0, n_occ=1)[0, 0]
    assert abs(mu) < 1e-6
    net, ne, nh = carrier_split(E, [mu], [300.0], 2, len(x), 2.0, n_occ=1)[:, 0, 0]
    assert 0 < ne < 1e-20 and ne == pytest.approx(nh, rel=1e-6)
    E2 = np.stack([-1.5 - 0.1 * x ** 2, hi], axis=1)                 # flatter (heavier) valence band
    mu2 = mu_for_doping(E2, [0.0], [300.0], 2, len(x), 2.0, -4.0, 4.0, n_occ=1)[0, 0]
    assert mu2 > 0.0



def test_projwfc_twin_only_when_present(tmp_path):
    """A named *_up projwfc brings its *_down twin only if the archive has it (SOC runs have *_up alone)."""
    import zipfile
    from skfitter.dft_archive import _projwfc_twin
    for members, expect in ((["r/x_projwfc_up"], None), (["r/x_projwfc_up", "r/x_projwfc_down"], "r/x_projwfc_down")):
        zp = tmp_path / f"a{len(members)}.zip"
        with zipfile.ZipFile(zp, "w") as z:
            for m in members:
                z.writestr(m, "x")
        assert _projwfc_twin(str(zp), {"projwfc": "r/x_projwfc_up"}).get("projwfc_down") == expect
