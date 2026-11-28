# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""SKFitter 1.1.3 fixes (claude/skfitter-open-issues.md S1-S6).

* S1 spin-orbit on a DFT run without spin-orbit: an error when its up and down bands are the same (hBN, NiO 3% when
  the data are there), a warning and a normal window for a collinear run whose bands differ (MnTe; PRAYOGA's
  Iron-Magnetic example when present).
* S2 sparse on-site matrices and k batches: the bands are those of the reference path and of unbatched evaluation;
  no dense (n_keys, D, D) array.
* S3 λ between a selected subshell and an unselected one of the same family stays (L couples them).
* S4 magnetism from the site moments: compensated runs, the info text, the band window counting both spins.
* S6 a saved fit loads into a model whose orbitals are listed in another order (on-site mixing matrices permuted).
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
PRAYOGA = os.path.join(os.path.dirname(_paths.ROOT), "PRAYOG-Code")
NIO3_ZIP = os.path.join(PRAYOGA, "examples", "dft", "dft-nio-compare", "Results", "NiO-3V-withU.zip")
NIO3_FIT = os.path.join(_paths.ROOT, "skextra", "experiments", "nio", "out_vac3_u_stoner_fit",
                        "nio_vac3_u_stoner_fit_fit.json")
QUIET = lambda *a, **k: None  # noqa: E731


def _mnte_cfg(**kw):
    import _examples_structure as X
    c = {**X.cfg("mnte-qe"), "orbital_config": {"Mn": ["s", "dz2", "d_e1", "d_e2"], "Te": ["pz", "pxy"]},
         "magnetic_orbitals": {"Mn": ["dz2", "d_e1", "d_e2"]}, "n_bands_below": 22, "n_bands_above": 8,
         "n_neighbors": 5, "hopping_mode": "shell", "fit_eta": False, "fixed_eta": 2.5, "include_soc": False}
    c.update(kw)
    return c


def _vec(f, p):
    return f._param_vec_to_dict(np.array([p[k] for k in f._get_param_keys()], float))


def _rmse(f, p):
    E, D = f._selected_bands(p)
    return float(np.sqrt(np.nanmean((E - D) ** 2)) * 1000)


# -- S1 ---------------------------------------------------------------------------------------------------------------
def test_soc_on_a_run_without_soc_is_refused():
    import _examples_structure as X
    from skfitter.core import SKFitter
    with pytest.raises(ValueError, match="spin-orbit needs a DFT run with spin-orbit"):
        X.fitter("hbn-valley", {**X.cfg("hbn-valley"), "include_soc": True})
    assert "this run has none" in SKFitter.SOC_WITHOUT_SOC_DATA


def test_soc_on_a_collinear_magnet_warns():
    import _examples_structure as X
    with pytest.warns(UserWarning, match="λ is not determined by this DFT run"):
        f = X.fitter("mnte-qe", _mnte_cfg(include_soc=True))
    assert f.is_magnetic and f.soc and len(f.target_indices) > 0


IRON = os.path.join(PRAYOGA, "examples", "skfitter", "iron-magnetic")


@pytest.mark.skipif(not os.path.isfile(os.path.join(IRON, "vasprun.xml")),
                    reason="PRAYOGA's Iron-Magnetic example not available")
def test_soc_on_prayoga_iron_magnetic_warns():
    """PRAYOGA's Iron-Magnetic example: collinear VASP (spin-polarised, no spin-orbit) with soc = true - fits with a
    warning and a non-empty window (its example.json set-up)."""
    from skfitter import workflow as J
    from skfitter.core import SKFitter
    with open(os.path.join(IRON, "example.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)["cfg"]
    with J.captured(QUIET), pytest.warns(UserWarning, match="λ is not determined"):
        f = SKFitter(vasprun_path=os.path.join(IRON, "vasprun.xml"), kpoints_path=os.path.join(IRON, "KPOINTS"),
                     orbital_config=cfg["orbital_config"], magnetic_orbitals=cfg["magnetic_orbitals"],
                     include_soc=True, n_bands_below=cfg["n_bands_below"], n_bands_above=cfg["n_bands_above"],
                     n_neighbors=cfg["n_neighbors"])
    assert f.is_magnetic and f.soc and len(f.target_indices) > 0


# -- S2 ---------------------------------------------------------------------------------------------------------------
def test_sparse_onsite_terms_and_k_batches(ref):
    """SOC + on-site mixing + per-class exchange: the fast bands equal the reference path; the on-site terms are
    stored as their non-zero entries only; evaluating in k batches gives the same bands."""
    import _examples_structure as X
    f = X.fitter("mnte-qe", _mnte_cfg(onsite_mixing=True, site_classes="magnetic", exchange="stoner",
                                      site_moments=[4.5, -3.5, 0.0, 0.0]))
    keys = f._get_param_keys()
    rng = np.random.default_rng(1)
    p = {**{k: 0.2 * rng.normal() for k in keys}, **{k: v for k, v in {**f.split_start(ref), **ref}.items()
                                                      if k in keys and not k.startswith("e_mix")}}
    assert any(k.startswith("e_mix") for k in keys)
    pv = _vec(f, p)
    assert f.check_fast_model(np.array([p[k] for k in keys]), n_k=6, verbose=False)
    fm = f._prepare_fast_model()
    assert "L" not in fm and fm["L_sparse"].shape[0] == len(fm["static_keys"])
    assert fm["L_sparse"].shape[1] < fm["D"] ** 2 / 4            # far fewer entries than a dense D x D per key
    E = f._fast_bands(pv, fm["phase_full"])
    old = f.FAST_CHUNK_BYTES
    try:
        f.FAST_CHUNK_BYTES = 1                                    # one k-point per batch
        assert f._k_batch() == 1
        assert np.allclose(f._fast_bands(pv, fm["phase_full"]), E, atol=1e-12)
    finally:
        f.FAST_CHUNK_BYTES = old


def test_sparse_onsite_with_spin_orbit():
    import _examples_structure as X
    f = X.fitter("iron-soc-qe")
    keys = f._get_param_keys()
    assert any(k.startswith("lambda_") for k in keys)
    rng = np.random.default_rng(3)
    assert f.check_fast_model(0.3 * rng.normal(size=len(keys)), n_k=5, verbose=False)


# -- S3 ---------------------------------------------------------------------------------------------------------------
def test_soc_coupling_to_an_unselected_subshell_stays():
    """soc_orbitals {Ni: [d_e1]}: λ inside d_e1 and the blocks d_e1-dz2 and d_e1-d_e2 (L couples m = ±1 with m = 0
    and ±2); nothing inside the unselected dz2 (L_z = 0 there) or d_e2 alone. Ticking only dz2 gives its couplings to
    the others (dz2 has no L.S inside: its spin-orbit coupling is the coupling to e_1)."""
    from skfitter.core import soc_key
    subs = ["dz2", "d_e1", "d_e2"]
    keys = lambda so: {soc_key("Ni", a, b, so) for a in subs for b in subs} - {None}  # noqa: E731
    assert keys({"Ni": ["d_e1"]}) == {"lambda_Ni_d_e1", "lambda_Ni_d_e1_dz2", "lambda_Ni_d_e1_d_e2"}
    assert keys({"Ni": ["dz2"]}) == {"lambda_Ni_dz2", "lambda_Ni_d_e1_dz2", "lambda_Ni_d_e2_dz2"}
    assert keys({"Ni": ["d"]}) == {"lambda_Ni_d"}


# -- S4 ---------------------------------------------------------------------------------------------------------------
def _cell(name):
    with open(CELLS, encoding="utf-8") as fh:
        return json.load(fh)["cells"][name]


def test_magnetic_from_moments():
    from skfitter import workflow as J
    c = _cell("vac3")
    meta = {"sites": [{"symbol": s} for s in c["species"]], "moments": c["moments"], "magnetic": False, "soc": False}
    info = J.magnetic_from_moments(meta)
    assert info["magnetic"] and info["kind"] == "compensated"
    assert info["text"].startswith("compensated (site moments ±1.61–1.68 μB, net 0.00")
    assert J.magnetic_possible(meta)
    assert J.model_magnetic(meta, {"site_classes": "magnetic", "magnetic_orbitals": {"Ni": ["d"]}})
    assert not J.model_magnetic(meta, {})                       # 1.1.1's rule: opt-in with magnetic classes
    nm = {"sites": [{"symbol": "B"}, {"symbol": "N"}], "moments": None, "magnetic": False, "soc": False}
    assert J.magnetic_from_moments(nm)["text"] == "no" and not J.magnetic_possible(nm)
    c = _cell("vac19")
    meta = {"sites": [{"symbol": s} for s in c["species"]], "moments": c["moments"], "magnetic": True, "soc": False}
    assert J.magnetic_from_moments(meta)["text"] == "yes"


def test_dft_window_counts_both_spins_of_a_compensated_magnet():
    from skfitter import workflow as J
    E = np.tile(np.arange(8, dtype=float) - 4.5, (3, 1))         # 8 bands per spin, equal up and down
    dft = {"E": {"up": E, "down": E.copy()},
           "meta": {"nelect": 10, "magnetic": False, "soc": False, "moments": [1.6, -1.6],
                    "sites": [{"symbol": "Ni"}, {"symbol": "Ni"}]}}
    cfg = {"site_classes": "magnetic", "magnetic_orbitals": {"Ni": ["d"]}}
    w = J.dft_window(dft, False, 4, 2, cfg)
    assert w["vbm"] == 9 and w["indices"] == list(range(6, 12)) and w["nbands_total"] == 16
    assert J.dft_window(dft, False, 4, 2)["vbm"] == 4               # without the set-up: as before


@pytest.mark.skipif(not os.path.isfile(NIO3_ZIP), reason="NiO 3% V_O DFT (PRAYOG-Code examples) not available")
def test_nio_3pct_window_and_soc(tmp_path):
    from skfitter import workflow as J
    files = {}
    with zipfile.ZipFile(NIO3_ZIP) as z:
        for n in z.namelist():
            for role, suf in (("qe_xml", "_qe_bands.xml"), ("qe_bands_in", "_qe_bands.in"), ("qe_scf", "_qe_scf.out")):
                if n.endswith(suf):
                    files[role] = str(tmp_path / os.path.basename(n))
                    open(files[role], "wb").write(z.read(n))
    proj = str(tmp_path / "proj")
    dft = J.prepare_project(proj, "espresso", files, QUIET, QUIET)
    info = J.magnetic_from_moments(dft["meta"])
    assert info["kind"] == "compensated" and "net 0.00" in info["text"]
    cfg = {"site_classes": "magnetic", "magnetic_orbitals": {"Ni": ["s", "d_t2g", "d_eg"]}}
    w = J.dft_window(dft, False, 444, 260, cfg)
    assert len(w["indices"]) == 704 and w["vbm"] - w["indices"][0] + 1 == 444      # 444 below, 260 above
    from skfitter.core import SKFitter
    with J.captured(QUIET), pytest.raises(ValueError, match="spin-orbit needs a DFT run with spin-orbit"):
        SKFitter(dft_code="espresso", qe_xml_path=files["qe_xml"], qe_bands_input=files["qe_bands_in"],
                 qe_scf_path=files["qe_scf"], orbital_config={"Ni": ["s", "d"], "O": ["p"]}, include_soc=True,
                 n_bands_below=6, n_bands_above=5, n_neighbors=2)


# -- S6 ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ref():
    if not os.path.isfile(REF):
        pytest.skip("examples/mnte not available")
    from skfitter.core import SKFitter
    return SKFitter.read_param_file(REF)[0]


def test_fit_loads_with_orbitals_in_another_order(tmp_path, ref):
    import _examples_structure as X
    from skfitter import workflow as J
    a = X.fitter("mnte-qe", _mnte_cfg(onsite_mixing=True))
    keys = a._get_param_keys()
    rng = np.random.default_rng(7)
    p = {k: (0.3 * rng.normal() if k.startswith("e_mix") else ref.get(k, 0.1)) for k in keys}
    pa = _vec(a, p)
    Ea = a._compute_tb_bands(pa)
    path = str(tmp_path / "mnte_fit.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"metrics": {}, "settings": a._settings_snapshot(), "parameters": pa}, fh)
    b = X.fitter("mnte-qe", _mnte_cfg(onsite_mixing=True, orbital_config={"Mn": ["d_e2", "dz2", "s", "d_e1"],
                                                                           "Te": ["pxy", "pz"]}))
    assert b.site_orbitals[0] != a.site_orbitals[0]
    with J.captured(QUIET):
        assert b.load_optimised_params(param_file=path, strict=True, verbose=False)
    assert np.allclose(b.tb_bands, Ea, atol=1e-10)
    # the released MnTe fit (no mixing) into a reordered model: same RMSE
    c = X.fitter("mnte-qe", _mnte_cfg(orbital_config={"Mn": ["d_e1", "s", "d_e2", "dz2"], "Te": ["pxy", "pz"]}))
    with J.captured(QUIET):
        assert c.load_optimised_params(param_file=REF, strict=True, verbose=False)
    assert _rmse(c, c.opt_params) == pytest.approx(71.64, abs=0.01)


@pytest.mark.skipif(not (os.path.isfile(NIO3_ZIP) and os.path.isfile(NIO3_FIT)),
                    reason="NiO 3% V_O data / fit not available")
def test_nio_3pct_stoner_fit_loads_with_prayoga_orbital_order(tmp_path):
    from skfitter import workflow as J
    from skfitter.core import SKFitter
    files = {}
    with zipfile.ZipFile(NIO3_ZIP) as z:
        for n in z.namelist():
            for suf in ("_qe_bands.xml", "_qe_bands.in", "_qe_scf.out"):
                if n.endswith(suf):
                    files[suf] = str(tmp_path / os.path.basename(n))
                    open(files[suf], "wb").write(z.read(n))
    with J.captured(QUIET):
        f = SKFitter(dft_code="espresso", qe_xml_path=files["_qe_bands.xml"], qe_bands_input=files["_qe_bands.in"],
                     qe_scf_path=files["_qe_scf.out"],
                     orbital_config={"Ni": ["s", "p", "d_t2g", "d_eg"], "O": ["p"], "X": ["s"]},
                     magnetic_orbitals={"Ni": ["s", "d_t2g", "d_eg"]}, n_bands_below=444, n_bands_above=260,
                     n_neighbors=5, hopping_mode="shell", extra_sites={"X": [[0.25, 0.0, 0.0]]}, include_soc=False,
                     site_classes="magnetic", exchange="stoner", stoner_orbitals={"Ni": ["d_t2g", "d_eg"]})
        assert f.load_optimised_params(param_file=NIO3_FIT, strict=True, verbose=False)
    rep = f.fit_error_report(fermi_window=1.0)
    assert rep["all"] == pytest.approx(186.23, abs=0.01) and rep["near_fermi"] == pytest.approx(64.73, abs=0.01)
