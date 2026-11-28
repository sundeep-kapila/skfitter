# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""S9: a non-orthogonal model's Löwdin H(R) is sampled with 1 k-point along every lattice direction its hoppings do
not reach (hBN monolayer: n×n×1), for the automatic mesh, the default mesh and a given mesh (reduced, with a note).
The rule is the one PRAYOGA's export applied before 1.1.4 (products/skfitter.py periodic_mesh), so both give the same
mesh for the same model."""
import tempfile

import numpy as np
import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs the SKFitter science stack")


@pytest.fixture(scope="module")
def hbn():
    import _examples_structure as X
    from _helpers import random_params
    f = X.fitter("hbn-valley", {**X.cfg("hbn-valley"), "non_orthogonal": True})
    f.opt_params = random_params(f, seed=3)
    from skfitter import wannier as W
    return f, W.kernel_of(f)


def _quiet(*a, **k):
    pass


def test_reach_and_default_mesh(hbn):
    from skfitter import wannier as W
    f, kern = hbn
    assert kern.non_orthogonal
    assert kern.reach[2] == 0 and kern.reach[0] > 0 and kern.reach[1] > 0
    assert W.periodic_axes(kern) == [True, True, False]
    m = W.default_mesh(kern)
    assert m[2] == 1 and m[0] == max(12, 6 * kern.reach[0] + 6)


def test_vacuum_direction_adds_nothing(hbn):
    """Sampling the vacuum direction gives the same H(R) as one point there: only R_3 = 0 blocks, equal values."""
    from skfitter import wannier as W
    _, kern = hbn
    b3, _ = W.hr_blocks(kern, [8, 8, 8])
    b1, used = W.hr_blocks(kern, [8, 8, 1])
    assert used == [8, 8, 1]
    assert all(R[2] == 0 for R in b3) and set(b3) == set(b1)
    assert max(np.max(np.abs(b3[R] - b1[R])) for R in b1) < 1e-9


def test_automatic_mesh_is_flat_and_matches_prayogas_rule(hbn):
    from skfitter import wannier as W
    f, kern = hbn
    info = W.export(f, tempfile.mkdtemp(prefix="skm_"), "hbn", formats=("npz",), log=_quiet)
    assert info["mesh"][2] == 1
    assert info["mesh_note"] == "automatic k-mesh, 1 along a3 (no hopping along it)"
    # PRAYOGA 3ec1cf8: [max(n, 2 reach + 2) if reach > 0 else 1] for n in 12, 16, ... until the RMS <= tol
    expect = None
    for n in W.AUTO_MESHES:
        m = [max(n, 2 * int(r) + 2) if r > 0 else 1 for r in kern.reach]
        blocks, _ = W.hr_blocks(kern, m)
        err = W.band_rms_near_fermi(blocks, lambda kc: np.linalg.eigvalsh(f._tb_orthogonal_hamiltonians(kc)),
                                    kern.lattice)
        expect = m
        if err <= 1e-3:
            break
    assert info["mesh"] == expect
    assert [t["mesh"] for t in info["tried"]][-1] == expect
    rep = W.compare_bands(f, info["files"]["npz"], n_random=50)
    assert rep["sets"]["random"]["rms_near_fermi_meV"] < 1.0


def test_given_mesh_is_reduced_with_a_note(hbn):
    from skfitter import wannier as W
    f, _ = hbn
    said = []
    info = W.export(f, tempfile.mkdtemp(prefix="skm_"), "hbn", mesh=[6, 6, 6], formats=("npz",), log=said.append)
    assert info["mesh"] == [6, 6, 1]
    note = "k-mesh 6×6×6 reduced to 6×6×1: the model has no hopping along a3."
    assert info["mesh_note"] == note and any(note in s for s in said)
    same = W.export(f, tempfile.mkdtemp(prefix="skm_"), "hbn", mesh=[6, 6, 1], formats=("npz",), log=_quiet)
    assert same["mesh_note"] == "" and set(same["blocks"]) == set(info["blocks"])
    assert W.periodic_mesh(hbn[1], [6, 6, 6]) == ([6, 6, 1], note)

