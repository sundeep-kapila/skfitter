# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Site classes with magnetic moments ([model] site_classes = "magnetic") and the exchange splitting per class
([model] exchange = "class"), SKFitter 1.1.1.

* NiO AFM-II (4-atom cell): the up / down Ni stay one class (an operation times time reversal joins them) - the
  classes of the structure alone; a ferrimagnetic version (unequal moments) splits them; noise below moment_tol
  does not.
* The NiO vacancy supercells (DFT positions and moments): 3% V_O (compensated) keeps up / down pairing in every Ni
  class; 19% V_O (ferrimagnetic) splits sites 8-11 (+1.22 μB) from 24-27 (-1.06 μB).
* MnTe (the paper's model, examples/mnte): same classes and bands under both settings; the 1.1.0 fit loads
  unchanged into the default model and starts the per-class model with the same bands; global -> class keys in
  start values, bounds and fixed values; settings recorded; SKModel round trip.
* A ferrimagnetic toy (MnTe with unequal Mn moments): the classes split, the spectrum at Γ is no longer
  spin-degenerate, and a fit of the two class exchange values recovers both.
"""
import json
import os

import numpy as np
import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs scipy and pymatgen")

CELLS = os.path.join(_paths.ROOT, "tests", "data", "nio_vacancy_cells.json")
REF = os.path.join(_paths.ROOT, "examples", "mnte", "reference", "mnte_fit.json")


def _nio_afm_ii(a=4.177):
    from pymatgen.core import Lattice, Structure
    lat = Lattice(a * np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]]))
    return Structure(lat, ["Ni", "Ni", "O", "O"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])


def _structure_classes(st):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ds = SpacegroupAnalyzer(st, symprec=1e-3).get_symmetry_dataset()
    eq = getattr(ds, "equivalent_atoms", None)
    return [int(v) for v in (eq if eq is not None else ds["equivalent_atoms"])]


def _cell(name):
    from pymatgen.core import Lattice, Structure
    with open(CELLS, encoding="utf-8") as f:
        c = json.load(f)["cells"][name]
    return Structure(Lattice(c["lattice"]), c["species"], c["frac"]), c["moments"]


def _partition(eq):
    out = {}
    for i, r in enumerate(eq):
        out.setdefault(int(r), []).append(i)
    return sorted(out.values())


# -- the classes ----------------------------------------------------------------------------------------------------
def test_nio_afm_ii_keeps_its_classes():
    from skfitter.core import magnetic_site_classes
    st = _nio_afm_ii()
    info = magnetic_site_classes(st, [1.68, -1.68, 0.0, 0.0])
    assert info["equivalent"] == _structure_classes(st) == [0, 0, 2, 2]
    assert info["n_antiunitary"] > 0                                 # up and down joined by an operation x T


def test_ferrimagnet_and_moment_tolerance():
    from skfitter.core import magnetic_site_classes
    st = _nio_afm_ii()
    assert magnetic_site_classes(st, [1.60, -1.20, 0.0, 0.0])["equivalent"][:2] == [0, 1]
    assert magnetic_site_classes(st, [1.68, -1.66, 0.01, -0.02])["equivalent"] == [0, 0, 2, 2]     # noise: one class
    assert magnetic_site_classes(st, [1.68, -1.66, 0.0, 0.0], moment_tol=1e-3)["equivalent"][:2] == [0, 1]


def test_nio_3pct_vacancy_keeps_up_down_pairing():
    """Compensated 3% V_O cell (recipe positions; moments = signs x size, and the DFT moments): every Ni class has
    as many up as down sites, and every class lies inside a class of the structure. (The AFM-II order along [111]
    lowers the vacancy's cubic site symmetry, so a few structural classes split, e.g. the two Ni on the [111] axis
    through the vacancy from the other six second neighbours.)"""
    from skfitter.core import magnetic_site_classes
    st, mom = _cell("vac3")
    struct = _structure_classes(st)
    for m in ([1.68 * np.sign(v) if abs(v) > 0.5 else 0.0 for v in mom], mom):
        eq = magnetic_site_classes(st, m)["equivalent"]
        for cls in _partition(eq):
            assert len({struct[i] for i in cls}) == 1                  # a refinement of the structure's classes
            if st[cls[0]].specie.symbol == "Ni":
                up = sum(1 for i in cls if m[i] > 0)
                assert up == len(cls) - up, cls                         # up / down pairing kept
    eq = magnetic_site_classes(st, mom)["equivalent"]
    near = [i for i, v in enumerate(mom) if 1.5 < abs(v) < 1.65]       # the six Ni around the vacancy (1.61 μB)
    assert len(near) == 6 and len({eq[i] for i in near}) == 1


def test_nio_19pct_vacancy_splits_the_ferrimagnetic_ni():
    from skfitter.core import magnetic_site_classes
    st, mom = _cell("vac19")
    struct = _structure_classes(st)
    assert struct[8] == struct[24]                                      # merged without the moments (1.1.0)
    info = magnetic_site_classes(st, mom)
    eq = info["equivalent"]
    assert {eq[i] for i in range(8, 12)} == {8} and {eq[i] for i in range(24, 28)} == {24}
    assert info["n_antiunitary"] == 0                                   # no operation x T: ferrimagnet


# -- the model: MnTe (examples/mnte) --------------------------------------------------------------------------------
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


def _rmse(f, p):
    E, D = f._selected_bands(p)
    return float(np.sqrt(np.nanmean((E - D) ** 2)) * 1000)


def _vec(f, p):
    return f._param_vec_to_dict(np.array([p[k] for k in f._get_param_keys()], float))


@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("examples/mnte not available")
    from skfitter.core import SKFitter
    return SKFitter.read_param_file(REF)[0]


def test_mnte_same_classes_and_bands(ref):
    from skfitter import workflow as J
    a = _fitter()
    with J.captured(lambda *x, **k: None):
        assert a.load_optimised_params(param_file=REF, verbose=False)     # the 1.1.0 fit loads unchanged
    assert _rmse(a, a.opt_params) == pytest.approx(71.64, abs=0.01)     # = examples/mnte/reference report
    b = _fitter(site_classes="magnetic")
    assert list(b.eq_site_map) == list(a.eq_site_map) == [0, 0, 2, 2]
    assert b._get_param_keys() == a._get_param_keys()
    pb = _vec(b, ref)
    assert np.allclose(b._compute_tb_bands(pb), a._compute_tb_bands(a.opt_params), atol=1e-12)
    c = _fitter(site_classes="magnetic", exchange="class")
    keys = c._get_param_keys()
    assert [k for k in keys if k.startswith("delta")] == ["delta_spin_orbit0_Mn_dz2", "delta_spin_orbit0_Mn_d_e1",
                                                          "delta_spin_orbit0_Mn_d_e2"]
    with J.captured(lambda *x, **k: None):
        assert not c.load_optimised_params(param_file=REF, verbose=False)   # exchange differs: refused (strict)
    start = {**c.split_start(ref), **ref}                                  # global -> class start
    assert c.class_start(ref) == {k: v for k, v in c.split_start(ref).items() if k.startswith("delta_spin_orbit")}
    assert all(start[f"delta_spin_orbit0_Mn_{x}"] == ref[f"delta_spin_Mn_{x}"] for x in ("dz2", "d_e1", "d_e2"))
    pc = _vec(c, start)
    assert np.allclose(c._compute_tb_bands(pc), a.tb_bands, atol=1e-12)
    st = c._settings_snapshot()
    assert st["site_classes"] == "magnetic" and st["exchange"] == "class" and st["site_class_map"] == [0, 0, 2, 2]
    assert "site_classes" not in a._settings_snapshot() and "exchange" not in a._settings_snapshot()
    # the model file keeps the classes and the per-class exchange (and a model object built without them reads the
    # exchange mode from the parameter names)
    from skfitter.model.sk import SKModel
    m = SKModel.from_dict(SKModel.from_fitter(c, params=pc).to_dict())
    assert m.exchange == "class" and m.site_classes == "magnetic"
    k = np.array([0.1, 0.2, 0.05]) @ c.structure.lattice.reciprocal_lattice.matrix
    assert np.allclose(np.linalg.eigvalsh(m.bloch(k)), np.linalg.eigvalsh(c.build_hamiltonian(k, pc)), atol=1e-9)
    f2 = m.fitter                                                       # (on-site blocks only: no bonds)
    h1 = f2.build_hamiltonian(np.zeros(3), pc)
    del f2.exchange
    assert np.allclose(f2.build_hamiltonian(np.zeros(3), pc), h1, atol=1e-12)


def test_global_keys_fill_every_class():
    from skfitter.core import expand_global_exchange
    keys = ["e_orbit0_Ni_s", "delta_spin_orbit0_Ni_d_eg", "delta_spin_orbit8_Ni_d_eg", "delta_spin_orbit24_Ni_d_eg"]
    out = expand_global_exchange({"delta_spin_Ni_d_eg": 8.4, "delta_spin_orbit24_Ni_d_eg": 7.0, "v_x": 1.0}, keys)
    assert out == {"delta_spin_orbit0_Ni_d_eg": 8.4, "delta_spin_orbit8_Ni_d_eg": 8.4,
                   "delta_spin_orbit24_Ni_d_eg": 7.0, "v_x": 1.0}
    # a global key that is this model's own (exchange = "global") stays as it is
    assert expand_global_exchange({"delta_spin_Ni_d_eg": 1.0}, ["delta_spin_Ni_d_eg"]) == {"delta_spin_Ni_d_eg": 1.0}


def test_cli_fix_on_a_global_key_fixes_every_class(tmp_path, ref):
    """[fit.initial] / [fit.fix] with the global name act on every class (cli._starting_values)."""
    from skfitter import cli
    c = _fitter(site_classes="magnetic", exchange="class", site_moments=[4.5, -3.5, 0.0, 0.0])
    conf = {"start": {"set": "default", "from": None, "initial": {"delta_spin_Mn_dz2": 6.5},
                      "bounds": {}, "fix": {"delta_spin_Mn_d_e1": 7.25}}, "cfg": _cfg()}
    import _examples_structure as X
    _, dft = X.project("mnte-qe")
    init, bounds = cli._starting_values(conf, c, dft, lambda *a, **k: None)
    for n in (0, 1):
        assert init[f"delta_spin_orbit{n}_Mn_dz2"] == 6.5
        assert init[f"delta_spin_orbit{n}_Mn_d_e1"] == 7.25
        lo, hi = bounds[f"delta_spin_orbit{n}_Mn_d_e1"]
        assert hi - lo < 1e-5


# -- a ferrimagnetic toy --------------------------------------------------------------------------------------------
def test_ferrimagnet_splits_and_a_fit_recovers_two_exchange_values(ref):
    f = _fitter(site_classes="magnetic", exchange="class", site_moments=[4.5, -3.5, 0.0, 0.0])
    assert list(f.eq_site_map)[:2] == [0, 1]
    keys = f._get_param_keys()
    true = {**f.split_start(ref), **ref}
    for x, scale in (("dz2", 0.8), ("d_e1", 0.85), ("d_e2", 0.9)):
        true[f"delta_spin_orbit1_Mn_{x}"] = scale * ref[f"delta_spin_Mn_{x}"]
    p = _vec(f, true)
    E0 = np.linalg.eigvalsh(f.build_hamiltonian(np.zeros(3), _vec(f, {**f.split_start(ref), **ref})))
    E1 = np.linalg.eigvalsh(f.build_hamiltonian(np.zeros(3), p))
    assert np.abs(E0[0::2] - E0[1::2]).max() < 1e-8                     # equal classes: spin-degenerate at Γ
    assert np.abs(E1[0::2] - E1[1::2]).max() > 0.1                      # ferrimagnet: split
    f._set_active_k(None)
    E, _ = f._selected_bands(p)
    f.target_dft_bands = np.array(E, float)                             # synthetic data of the ferrimagnet
    f._active = None
    init = {k: float(true[k]) for k in keys}
    bounds = {k: (init[k] - 1e-6, init[k] + 1e-6) for k in keys}
    dk = [k for k in keys if k.startswith("delta_spin_orbit")]
    for k in dk:                                                        # every class starts at the global value
        init[k] = float(ref[f"delta_spin_Mn_{k.split('_Mn_')[1]}"])
        bounds[k] = (3.0, 12.0)
    f.fit(initial_params=init, custom_bounds=bounds, method="ls", n_starts=1, seed=0, refine=True,
          refine_max_nfev=200)
    for k in dk:
        assert f.opt_params[k] == pytest.approx(true[k], abs=1e-4), k
