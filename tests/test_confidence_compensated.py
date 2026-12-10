# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Issue 41: `skfitter confidence` on a compensated antiferromagnet modelled with both spin channels
(site_classes = "magnetic"). The DFT data keep one channel (up = down), while the fitter's band list is the
spin-doubled sort(up + down) and target_indices index it; the confidence checks now read the single channel through
confidence.fitter_bands (band j of the doubled list = band j // 2). Toy: the MnTe example with its spin-down
eigenvalues replaced by the spin-up ones (a compensated MnTe-like magnet; Mn moments +-m from its SCF output)."""
import os
import shutil

import numpy as np
import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs the SKFitter science stack")


@pytest.fixture(scope="module")
def compensated(tmp_path_factory):
    from skfitter import cli, core
    real = core.read_qe_xml

    def equal_spins(path, *a, **k):
        d = dict(real(path, *a, **k))
        if d.get("eig_down") is not None:
            d["eig_down"] = np.array(d["eig_up"], float).copy()
        return d
    mp = pytest.MonkeyPatch()
    mp.setattr(core, "read_qe_xml", equal_spins)
    d = tmp_path_factory.mktemp("comp") / "mnte"
    shutil.copytree(os.path.join(_paths.ROOT, "examples", "mnte"), d)
    p = d / "skfitter.toml"
    p.write_text(p.read_text(encoding="utf-8").replace('eta = 2.5', 'eta = 2.5\nsite_classes = "magnetic"'),
                 encoding="utf-8")
    try:
        conf = cli.load_config(str(p))
        dft = cli._project(conf, cli._quiet)
        f = cli._fitter(conf, cli._quiet)
    finally:
        mp.undo()
    from _helpers import random_params
    f.opt_params = random_params(f, 1)
    return f, dft


def test_the_toy_is_a_compensated_magnet_fitted_with_both_channels(compensated):
    from skfitter import workflow as J
    f, dft = compensated
    assert J.magnetic_from_moments(dft["meta"])["kind"] == "compensated"
    assert dft["E"]["down"] is None and f.is_magnetic
    nb = np.shape(dft["E"]["up"])[1]
    assert f._all_dft_energies.shape[1] == 2 * nb and max(f.target_indices) >= nb      # the case that crashed


def test_fitter_bands_is_the_fitters_doubled_list(compensated):
    from skfitter.confidence import fitter_bands
    f, dft = compensated
    E2 = fitter_bands(f, dft["E"]["up"])
    assert np.allclose(E2, f._all_dft_energies, atol=1e-9)
    assert np.allclose(E2[:, f.target_indices], f.target_dft_bands, atol=1e-9)
    P2 = fitter_bands(f, dft["P"]["up"])
    assert np.array_equal(P2[:, 0::2], P2[:, 1::2])


def test_confidence_runs_and_reads_the_right_states(compensated):
    from skfitter import confidence as C, workflow as J
    f, dft = compensated
    rep = J.confidence(f, dft)                     # IndexError in dft_states before the fix
    lines = C.summary_lines(rep)
    assert any(l.startswith("M2") for l in lines) and any(l.startswith("M3") for l in lines)
    chans = sorted({(s.specie.symbol, f.FAMILY_MAP[o]) for s, labs in zip(f.structure, f.site_orbitals) for o in labs})
    d = C.dft_states(f, dft, chans)
    assert np.allclose(d["E"], f.target_dft_bands, atol=1e-9)
    t0 = f.target_indices[0]
    pair = [i for i in range(len(f.target_indices)) if (t0 + i) % 2 == 0 and i + 1 < len(f.target_indices)]
    assert np.allclose(d["C"][:, pair], d["C"][:, [i + 1 for i in pair]], atol=1e-12)   # both spins of a level


def test_non_magnetic_and_soc_data_are_unchanged():
    from skfitter.confidence import fitter_bands

    class F:
        is_magnetic, include_soc, target_indices = False, False, [0, 1]
    a = np.arange(12.0).reshape(2, 6)
    assert fitter_bands(F(), a) is not None and np.array_equal(fitter_bands(F(), a), a)
    F.is_magnetic, F.include_soc = True, True
    assert np.array_equal(fitter_bands(F(), a), a)
    F.include_soc, F._all_dft_energies = False, np.zeros((2, 6))          # spin-polarised data with both channels
    assert np.array_equal(fitter_bands(F(), a), a)
    F._all_dft_energies = np.zeros((2, 12))                                 # doubled list, but the data carry down
    assert np.array_equal(fitter_bands(F(), a, {"E": {"up": a, "down": a}}), a)
    assert fitter_bands(F(), a).shape == (2, 12)


def _nio3():
    import test_fixes_113 as T
    return T.NIO3_ZIP, T.NIO3_FIT


@pytest.mark.skipif(not all(os.path.isfile(p) for p in _nio3()), reason="NiO 3% V_O data / fit not available")
def test_nio_3pct_stoner_fit_confidence(tmp_path):
    """The NiO 3 % V_O cell (compensated, 764 states, both channels): confidence runs on the CLI's Stoner fit."""
    import zipfile

    from skfitter import confidence as C, workflow as J
    from skfitter.core import SKFitter
    zpath, fit = _nio3()
    files = {}
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            for suf in ("_qe_bands.xml", "_qe_bands.in", "_qe_scf.out", "_qe_projwfc_up"):
                if n.endswith(suf):
                    files[suf] = str(tmp_path / os.path.basename(n))
                    with open(files[suf], "wb") as fh:
                        fh.write(z.read(n))
    q = lambda *a, **k: None                                                       # noqa: E731
    with J.captured(q):
        f = SKFitter(dft_code="espresso", qe_xml_path=files["_qe_bands.xml"], qe_bands_input=files["_qe_bands.in"],
                     qe_scf_path=files["_qe_scf.out"],
                     orbital_config={"Ni": ["s", "d_t2g", "d_eg", "p"], "O": ["p"], "X": ["s"]},
                     magnetic_orbitals={"Ni": ["s", "d_t2g", "d_eg"]}, n_bands_below=444, n_bands_above=260,
                     n_neighbors=5, hopping_mode="shell", extra_sites={"X": [[0.25, 0.0, 0.0]]}, include_soc=False,
                     site_classes="magnetic", exchange="stoner", stoner_orbitals={"Ni": ["d_t2g", "d_eg"]})
        assert f.load_optimised_params(param_file=fit, strict=True, verbose=False)
        dft = J.load_dft_espresso(files["_qe_bands.xml"], files["_qe_bands.in"], files["_qe_scf.out"],
                                  files["_qe_projwfc_up"], log=q)
    assert dft["E"]["down"] is None and f._all_dft_energies.shape[1] == 2 * np.shape(dft["E"]["up"])[1]
    rep = J.confidence(f, dft)
    m3 = rep["metrics"]["M3"]
    assert C.summary_lines(rep) and m3
