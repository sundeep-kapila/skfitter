# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""S8: the fit report, the orbital suggestions, the spin-resolved bands and the confidence checks are public
functions in skfitter.workflow (fit_report, suggest, spin_bands, confidence); the command line calls them. Their
output equals SKFitter 1.1.3's CLI output (checked on the graphene, MnTe and iron examples when 1.1.4 was made:
stdout and every written file identical); these tests pin the functions and that the CLI goes through them."""
import json
import os
import shutil

import numpy as np
import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs the SKFitter science stack")


def _example(tmp_path, name):
    d = tmp_path / name
    shutil.copytree(os.path.join(_paths.ROOT, "examples", name), d)
    (d / "out").mkdir(exist_ok=True)
    shutil.copy(d / "reference" / f"{name}_fit.json", d / "out" / f"{name}_fit.json")
    from skfitter import cli
    conf = cli.load_config(str(d / "skfitter.toml"))
    return conf


@pytest.fixture(scope="module")
def mnte(tmp_path_factory):
    from skfitter import cli
    conf = _example(tmp_path_factory.mktemp("rep"), "mnte")
    dft = cli._project(conf, cli._quiet)
    return conf, dft, cli._load_fit(conf, cli._quiet)["fitter"]


@pytest.fixture(scope="module")
def graphene(tmp_path_factory):
    from skfitter import cli
    conf = _example(tmp_path_factory.mktemp("rep"), "graphene")
    dft = cli._project(conf, cli._quiet)
    return conf, dft, cli._load_fit(conf, cli._quiet)["fitter"]


def test_fit_report(mnte):
    from skfitter import workflow as J
    conf, _, f = mnte
    bounds = {k: [v - 1.0, v] for k, v in list(f.opt_params.items())[:2]}      # two parameters on their upper bound
    r = {"rmse": J.fit_rmse(f), "report": J.error_report(f), "bounds": bounds, "cancelled": True}
    out = J.fit_report(f, r, 12.34, name="mnte")
    assert list(out)[:3] == ["name", "n_params", "rmse_meV"]
    assert out["n_params"] == len(f._get_param_keys()) and out["wall_s"] == 12.3 and out["stopped"] is True
    assert sorted(out["at_bounds"]) == sorted(bounds)
    assert abs(out["rmse_meV"] - 1e3 * r["rmse"]) < 0.01
    assert "name" not in J.fit_report(f, r, 1.0)
    assert J.at_bounds({"a": 1.0, "b": 0.5}, {"a": [0.0, 1.0], "b": [0.0, 1.0]}) == ["a"]


def test_cli_check_writes_fit_reports_dict(graphene, monkeypatch, tmp_path):
    from skfitter import cli, workflow as J
    conf, _, _ = graphene
    seen = []
    real = J.fit_report

    def spy(*a, **k):
        seen.append(real(*a, **k))
        return seen[-1]
    monkeypatch.setattr(J, "fit_report", spy)
    d = tmp_path / "g"
    shutil.copytree(os.path.dirname(conf["path"]), d)
    assert cli.main(["check", str(d / "skfitter.toml")]) == 0
    with open(d / "out" / "graphene_report.json", encoding="utf-8") as fh:
        assert json.load(fh) == json.loads(json.dumps(seen[-1]))


def test_suggest(mnte):
    from skfitter import workflow as J
    conf, dft, _ = mnte
    r = J.suggest(conf["cfg"], dft, conf["output"], conf["opts"], log=lambda *a: None)
    st = r["setup"]
    assert st["model_orbitals"] == {"Mn": ["s", "dz2", "d_e1", "d_e2"], "Te": ["pz", "pxy"]}
    assert st["fermi_weight"] == 10.0 and st["fermi_window"] == 1.5 and st["electrons_per_state"] == 1.0
    assert st["bands"] == list(range(r["bands"][0], r["bands"][1] + 1))
    for m in ("absolute", "weighted"):
        add = r["suggested"][m]
        if add:
            for c in add:
                el, fam = c.split()
                assert fam in st["suggested_orbitals"][m][el]
        else:
            assert st["suggested_orbitals"][m] is None
    assert any(ch["family"] == "d" and ch.get("symmetry") for ch in r["channels"])
    r2 = J.suggest(conf["cfg"], dft, conf["output"], conf["opts"], bands=(r["bands"][0], r["bands"][0] + 3),
                   log=lambda *a: None)
    assert r2["setup"]["bands"] == list(range(r["bands"][0], r["bands"][0] + 4))


def test_spin_bands(mnte, graphene):
    from skfitter import workflow as J
    _, dft, f = mnte
    sb = J.spin_bands(f, dft)
    n_k = len(f.kpoints)
    assert sb["x"].shape == (n_k,) and sb["dft_up"].shape[0] == n_k == sb["tb_down"].shape[0]
    assert sb["tb_up"].shape[1] + sb["tb_down"].shape[1] <= f.total_dim
    assert sb["tick_labels"] and len(sb["ticks"]) == len(sb["tick_labels"])
    _, gdft, gf = graphene
    with pytest.raises(ValueError, match="spin-polarised"):
        J.spin_bands(gf, gdft)


def test_confidence(graphene):
    from skfitter import confidence as C, workflow as J
    conf, dft, f = graphene
    rep = J.confidence(f, dft, project_dir=conf["output"], name="graphene")
    assert rep["name"] == "graphene" and isinstance(rep["notes"], list)
    assert C.summary_lines(rep)
    rep2 = J.confidence(f, dft)                     # without a project folder: from the fitter (no off-path points)
    assert "name" not in rep2
    for k in ("notes", "name"):
        rep.pop(k, None), rep2.pop(k, None)
    assert json.dumps(rep, default=float, sort_keys=True) == json.dumps(rep2, default=float, sort_keys=True)
