# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""SKFitter 1.1.2: the Stoner-tied exchange ([model] exchange = "stoner": Δ of a class = I_<El>_<x> × |m_class|),
the fixed-η fallback of shell_start_from_decay, and the moment advisory of info / character --suggest.

* MnTe with unequal Mn moments (a ferrimagnetic toy): the I keys replace the per-class Δ; a family can keep one
  global Δ (stoner_orbitals); starts from a global fit (I = Δ / |m_ref|) and from a class fit (least-squares I);
  derived per-class Δ in the parameters, the settings and the model file; a fit recovers I.
* NiO 19% V_O (when the DFT archive and the fixed-Δ Stoner fit are present): I_eg = 5.009, I_t2g = 0.811 eV/μB with
  Δ_s = -0.350 fixed reproduce out_vac19_u_stoner (118.3 meV).
* A decay fit with a fixed η = 3.0 (free parameters only, no eta_*) starts a per-shell model with the same bands.
* Advisory: NiO 19% gives (a) (and (b)), NiO 3% gives (b) only, pristine NiO none.
"""
import json
import os
import zipfile

import numpy as np
import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs scipy and pymatgen")

REF = os.path.join(_paths.ROOT, "examples", "mnte", "reference", "mnte_fit.json")
CELLS = os.path.join(_paths.ROOT, "tests", "data", "nio_vacancy_cells.json")
NIO_ZIP = os.path.join(os.path.dirname(_paths.ROOT), "PRAYOG-Code", "examples", "dft", "dft-nio-compare", "Results",
                       "NiO-20V-withU.zip")
NIO_FIT = os.path.join(_paths.ROOT, "skextra", "experiments", "nio", "out_vac19_u_stoner", "nio_vac19_u_stoner_fit.json")
MOM = [4.5, -3.5, 0.0, 0.0]


def _cfg(**kw):
    import _examples_structure as X
    c = {**X.cfg("mnte-qe"), "orbital_config": {"Mn": ["s", "dz2", "d_e1", "d_e2"], "Te": ["pz", "pxy"]},
         "magnetic_orbitals": {"Mn": ["dz2", "d_e1", "d_e2"]}, "n_bands_below": 22, "n_bands_above": 8,
         "n_neighbors": 5, "hopping_mode": "shell", "fit_eta": False, "fixed_eta": 2.5, "include_soc": False}
    c.update(kw)
    return c


def _fitter(**kw):
    import _examples_structure as X
    return X.fitter("mnte-qe", _cfg(**kw))


def _vec(f, p):
    return f._param_vec_to_dict(np.array([p[k] for k in f._get_param_keys()], float))


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("examples/mnte not available")
    from skfitter.core import SKFitter
    return SKFitter.read_param_file(REF)[0]


X3 = ("dz2", "d_e1", "d_e2")


def test_stoner_keys_starts_and_saved_deltas(ref):
    f = _fitter(site_classes="magnetic", exchange="stoner", site_moments=MOM)
    assert f.class_abs_moments[0] == pytest.approx(4.5) and f.class_abs_moments[1] == pytest.approx(3.5)
    keys = f._get_param_keys()
    assert [k for k in keys if k.startswith(("I_", "delta"))] == [f"I_Mn_{x}" for x in X3]
    # from the global (moment-blind) fit: I = Δ / |m_ref|, m_ref = the largest class moment
    start = {**f.split_start(ref), **ref}
    for x in X3:
        assert start[f"I_Mn_{x}"] == pytest.approx(ref[f"delta_spin_Mn_{x}"] / 4.5)
    p = _vec(f, start)
    for x in X3:                                                       # derived per-class Δ = I |m|
        assert p[f"delta_spin_orbit0_Mn_{x}"] == pytest.approx(4.5 * start[f"I_Mn_{x}"])
        assert p[f"delta_spin_orbit1_Mn_{x}"] == pytest.approx(3.5 * start[f"I_Mn_{x}"])
    # from a class fit: least-squares I over its classes (exact when Δ ∝ |m|)
    c = _fitter(site_classes="magnetic", exchange="class", site_moments=MOM)
    cls = {**c.split_start(ref), **ref}
    for x in X3:
        cls[f"delta_spin_orbit0_Mn_{x}"], cls[f"delta_spin_orbit1_Mn_{x}"] = 0.9 * 4.5, 0.9 * 3.5
    cs = f.class_start(cls)
    assert all(cs[f"I_Mn_{x}"] == pytest.approx(0.9) for x in X3)
    # the same bands as the class model with those Δ
    pc = _vec(c, cls)
    pf = _vec(f, {**cls, **cs})
    assert np.allclose(f._compute_tb_bands(pf), c._compute_tb_bands(pc), atol=1e-10)
    st = f._settings_snapshot()
    assert st["exchange"] == "stoner" and st["class_moments"] == {"0": 4.5, "2": 0.0} | {"1": 3.5} or \
        (st["exchange"] == "stoner" and st["class_moments"]["0"] == 4.5 and st["class_moments"]["1"] == 3.5)
    rows = {r["class"]: r for r in f.exchange_table(pf)}
    assert rows[1]["moment"] == pytest.approx(3.5) and rows[1]["delta"]["d_e1"] == pytest.approx(0.9 * 3.5)
    # the model file carries the per-class Δ as numbers: a model object without moments gives the same H
    from skfitter.model.sk import SKModel
    m = SKModel.from_dict(SKModel.from_fitter(f, params={k: pf[k] for k in keys}).to_dict())
    assert m.exchange == "stoner"
    k = np.array([0.1, 0.2, 0.05]) @ f.structure.lattice.reciprocal_lattice.matrix
    assert np.allclose(np.linalg.eigvalsh(m.bloch(k)), np.linalg.eigvalsh(f.build_hamiltonian(k, pf)), atol=1e-9)
    g = m.fitter
    del g.exchange                                                     # (prayoga_tb.sk objects: no attribute)
    assert np.allclose(g.build_hamiltonian(np.zeros(3), m.params), m.fitter.build_hamiltonian(np.zeros(3), m.params))


def test_a_family_can_keep_one_global_delta(ref):
    f = _fitter(site_classes="magnetic", exchange="stoner", site_moments=MOM,
                stoner_orbitals={"Mn": ["d_e1", "d_e2"]})
    keys = f._get_param_keys()
    assert [k for k in keys if k.startswith(("I_", "delta"))] == ["delta_spin_Mn_dz2", "I_Mn_d_e1", "I_Mn_d_e2"]
    p = _vec(f, {**f.split_start(ref), **ref})
    assert p["delta_spin_orbit0_Mn_dz2"] == p["delta_spin_orbit1_Mn_dz2"] == pytest.approx(ref["delta_spin_Mn_dz2"])
    assert f._settings_snapshot()["stoner_orbitals"] == {"Mn": ["d_e1", "d_e2"]}


def test_ferrimagnetic_toy_fit_recovers_I(ref):
    f = _fitter(site_classes="magnetic", exchange="stoner", site_moments=MOM)
    keys = f._get_param_keys()
    start = {**f.split_start(ref), **ref}
    true = dict(start)
    for x, s in zip(X3, (1.12, 1.08, 1.15)):
        true[f"I_Mn_{x}"] = s * start[f"I_Mn_{x}"]
    p = _vec(f, true)
    f._set_active_k(None)
    E, _ = f._selected_bands(p)
    f.target_dft_bands = np.array(E, float)
    f._active = None
    init = {k: float(start[k]) for k in keys}
    bounds = {k: (init[k] - 1e-6, init[k] + 1e-6) for k in keys}
    for x in X3:
        bounds[f"I_Mn_{x}"] = (0.5, 4.0)
    f.fit(initial_params=init, custom_bounds=bounds, method="ls", n_starts=1, seed=0, refine=True, refine_max_nfev=200)
    for x in X3:
        assert f.opt_params[f"I_Mn_{x}"] == pytest.approx(true[f"I_Mn_{x}"], abs=1e-5)


@pytest.mark.skipif(not (os.path.isfile(NIO_ZIP) and os.path.isfile(NIO_FIT)),
                    reason="NiO 19% V_O data (PRAYOG-Code examples, skextra) not available")
def test_nio_19pct_stoner_reproduces_the_fixed_delta_fit(tmp_path):
    from skfitter import workflow as J
    from skfitter.core import SKFitter
    with zipfile.ZipFile(NIO_ZIP) as z:
        for n in z.namelist():
            if n.endswith(("_qe_bands.xml", "_qe_bands.in", "_qe_scf.out")):
                (tmp_path / os.path.basename(n)).write_bytes(z.read(n))
    pre = str(tmp_path / "nio_20v_withu_qe_")
    ex = {"X": [[0.25, 0.0, 0.0], [0.75, 0.5, 0.5], [0.25, 0.5, 0.5], [0.75, 0.0, 0.5], [0.25, 0.0, 0.5],
                [0.75, 0.5, 0.0]]}
    with J.captured(lambda *a, **k: None):
        f = SKFitter(dft_code="espresso", qe_xml_path=pre + "bands.xml", qe_bands_input=pre + "bands.in",
                     qe_scf_path=pre + "scf.out",
                     orbital_config={"Ni": ["s", "d_t2g", "d_eg", "p"], "O": ["p"], "X": ["s"]},
                     magnetic_orbitals={"Ni": ["s", "d_t2g", "d_eg"]}, n_bands_below=424, n_bands_above=250,
                     n_neighbors=5, hopping_mode="shell", extra_sites=ex, include_soc=False, site_classes="magnetic",
                     exchange="stoner", stoner_orbitals={"Ni": ["d_t2g", "d_eg"]})
    prev = SKFitter.read_param_file(NIO_FIT)[0]
    p = {**prev, **f.class_start(prev), "I_Ni_d_eg": 5.009, "I_Ni_d_t2g": 0.811, "delta_spin_Ni_s": -0.350}
    f._compute_tb_bands(_vec(f, p))
    assert 1e3 * J.fit_rmse(f) == pytest.approx(118.27, abs=0.05)


# -- shell starts from a fixed-η decay fit --------------------------------------------------------------------------
def test_shell_start_from_a_fixed_eta_decay_fit():
    import _examples_structure as X
    base = {**X.cfg("hbn-valley"), "n_neighbors": 3, "fit_eta": False, "non_orthogonal": False}
    d = X.fitter("hbn-valley", {**base, "hopping_mode": "decay", "fixed_eta": 3.0})
    rng = np.random.default_rng(4)
    free = {k: (-2.0 + 0.5 * rng.normal() if k.startswith("v_") else 0.3 * rng.normal()) for k in d._get_param_keys()}
    assert not any(k.startswith("eta_") for k in free)                  # fixed η: no eta_* among the free ones
    Ed = d._compute_tb_bands(_vec(d, free))
    for model_eta, saved_eta in ((2.5, 3.0), (3.0, None)):             # the saved fit's η, else the model's
        s = X.fitter("hbn-valley", {**base, "hopping_mode": "shell", "fixed_eta": model_eta})
        st = {**s.shell_start_from_decay(free, saved_eta), **free}
        Es = s._compute_tb_bands(_vec(s, st))
        assert np.abs(Es - Ed).max() < 1e-8
    assert d._settings_snapshot()["fixed_eta"] == 3.0                   # recorded for the next start


# -- moment advisory ------------------------------------------------------------------------------------------------
def _cell(name):
    with open(CELLS, encoding="utf-8") as fh:
        c = json.load(fh)["cells"][name]
    return c["species"], c["moments"]


def test_moment_advisory():
    from skfitter.workflow import moment_advice
    kinds = lambda adv: sorted({a["kind"] for a in adv})               # noqa: E731
    sym, mom = _cell("vac19")
    adv = moment_advice(sym, mom)
    assert "a" in kinds(adv)
    a = next(x for x in adv if x["kind"] == "a")
    assert "Ni9" in a["moments"] and "Ni25" in a["moments"] and "site_classes" in a["text"]
    sym, mom = _cell("vac3")
    adv = moment_advice(sym, mom)
    assert kinds(adv) == ["b"] and "exchange" in adv[0]["text"]
    assert any(abs(abs(v) - 1.609) < 0.01 for v in adv[0]["moments"].values())
    assert moment_advice(["Ni", "Ni", "O", "O"], [1.681, -1.681, 0.0, 0.0]) == []
