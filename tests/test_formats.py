# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Issue 38, step 1: every model file and property result is read with its format marker in either spelling,
prayog-... (written by SKFitter up to 1.1.x and PRAYOGA so far) and prayoga-... (the spelling a later release will
write); SKFitter 1.1.4 still writes prayog-... so older readers keep working."""
import json
import os

import numpy as np
import pytest

import _paths

science = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs the SKFitter science stack")
GRAPHENE = os.path.join(_paths.ROOT, "tests", "data", "models", "graphene_pz_model.json")


def test_spellings():
    from skfitter.formats import MARKERS, canonical_format, is_format, new_spelling
    for m in MARKERS:
        assert m.startswith("prayog-")
        assert canonical_format(m) == m == canonical_format(new_spelling(m))
        assert new_spelling(m) == "prayoga-" + m[len("prayog-"):]
        assert new_spelling(new_spelling(m)) == new_spelling(m)
        assert is_format({"format": new_spelling(m)}, m) and is_format({"format": m}, new_spelling(m))
    assert canonical_format("something-else") == "something-else" and canonical_format(None) is None
    assert not is_format({"format": "prayog-tb-model"}, "prayog-sk-model") and not is_format(None, MARKERS[0])


def _round_trip(tmp_path, d, read):
    """``d`` written with both spellings is read to the same object; the program's own writer keeps prayog-..."""
    from skfitter.formats import new_spelling
    assert d["format"].startswith("prayog-")
    out = []
    for spelling in (d["format"], new_spelling(d["format"])):
        p = tmp_path / f"m_{spelling}.json"
        p.write_text(json.dumps({**d, "format": spelling}), encoding="utf-8")
        out.append(read(str(p)))
    return out


def _check_models(a, b):
    for k in np.random.default_rng(4).normal(size=(3, 3)):
        assert np.allclose(a.bloch(k), b.bloch(k), atol=1e-12)


@science
def test_sk_and_modified_models(tmp_path):
    from skfitter.model import SKModel, apply, load_model, read_json, sublattice_mass
    g = SKModel.load(GRAPHENE)
    a, b = _round_trip(tmp_path, g.to_dict(), load_model)
    _check_models(a, b)
    a, b = _round_trip(tmp_path, g.to_dict(), SKModel.load)
    _check_models(a, b)
    m = apply(g, sublattice_mass(0.2, [0], [1]))
    d = m.to_dict()
    d["base"]["format"] = "prayoga-sk-model"                    # the base model with the new spelling, too
    a, b = _round_trip(tmp_path, d, load_model)
    _check_models(a, b)
    _check_models(a, m)
    p = m.save(str(tmp_path / "again_model.json"))
    raw = read_json(p)
    assert raw["format"] == "prayog-modified-model" and raw["base"]["format"] == "prayog-sk-model"


def test_tb_and_continuum_models(tmp_path):
    from skfitter.model import ContinuumModel, TBModel, load_model, textbook
    t = textbook.mos2_three_band()
    a, b = _round_trip(tmp_path, t.to_dict(), load_model)
    _check_models(a, b)
    a, b = _round_trip(tmp_path, t.to_dict(), TBModel.load)
    _check_models(a, b)
    assert TBModel.from_dict({**t.to_dict(), "format": "prayoga-tb-model"}).to_dict()["format"] == "prayog-tb-model"
    w = ContinuumModel({"diameter_nm": 20, "grid_nm": 4, "E0_meV": -3})
    a, b = _round_trip(tmp_path, w.to_dict(), load_model)
    assert a.n_sites == b.n_sites == w.n_sites
    assert ContinuumModel.from_dict({**w.to_dict(), "format": "prayoga-continuum-model"}).n_sites == w.n_sites


def test_property_result(tmp_path):
    from skfitter.properties.core.runner import FORMAT, VERSION, load_result
    d = {"format": FORMAT, "version": VERSION, "family": "test", "data": {"x": [1, 2]}}
    a, b = _round_trip(tmp_path, d, load_result)
    assert a["data"] == b["data"] == d["data"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({**d, "format": "prayogb-property-result"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Not a property result"):
        load_result(str(p))


def test_unknown_marker_is_still_refused(tmp_path):
    from skfitter.model import model_from_dict
    with pytest.raises(ValueError, match="Not an SKFitter model file"):
        model_from_dict({"format": "prayoga-other-model"})
