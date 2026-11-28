# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""A DFT run given as one zip ([dft] archive, [dft.extra] archive; skfitter.dft_archive) and the DFT spin texture
([dft] spin; skfitter.spin_texture): files found by role (QE names, a run's seed in front, a zip inside the zip as in
PRAYOGA's downloads), clear errors for missing or ambiguous files, the bands.x lsigma files read and checked against
the bands run, degenerate pairs, and VASP's projected magnetisation turned into <sigma>."""
import contextlib
import io
import os
import zipfile

import numpy as np
import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs scipy and pymatgen")

HBN = """
name = "hbn"
output = "out"

[dft]
code = "espresso"
{dft}

[model]
orbitals = {{ B = ["pz"], N = ["pz"] }}
bands_below = 1
bands_above = 1
neighbours = 2
"""

FE = """
name = "fe"
output = "out"

[dft]
code = "espresso"
{dft}

[model]
orbitals = {{ Fe = ["s", "p", "d"] }}
magnetic_orbitals = {{ Fe = ["d"] }}
bands_below = 4
bands_above = 1
neighbours = 2
soc = true
"""


def run(*argv):
    from skfitter.cli import main
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(list(argv))
    return code, out.getvalue()


def write_zip(path, files):
    """files: {member name: path on disk, or bytes, or {inner member: path} for a zip inside the zip}."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, src in files.items():
            if isinstance(src, dict):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as inner:
                    for n, p in src.items():
                        inner.write(p, n) if isinstance(p, str) else inner.writestr(n, p)
                z.writestr(name, buf.getvalue())
            elif isinstance(src, str):
                z.write(src, name)
            else:
                z.writestr(name, src)
    return str(path)


def filband(k, values, fmt):
    nk, nb = values.shape
    lines = [f" &plot nbnd={nb:4d}, nks={nk:6d} /"]
    for kk, row in zip(k, values):
        lines.append("           " + "".join(f"{c:10.6f}" for c in kk))
        for i in range(0, nb, 10):
            lines.append("".join(fmt.format(v) for v in row[i:i + 10]))
    return ("\n".join(lines) + "\n").encode()


def fake_spin(example, shift=0.0, drop=None, pair=False):
    """bands.x's four files for an example's bands run: its energies (absolute, eV) and made-up unit spins, with the
    with pair=True the first two bands made a Kramers-like pair (opposite spins, 2 meV apart: other energies than
    the bands run's)."""
    from skfitter import workflow as J
    d = _paths.example_dir(example)
    dft = J.load_dft_espresso(os.path.join(d, "qe_bands.xml"), os.path.join(d, "qe_bands.in"),
                              os.path.join(d, "qe_scf.out"), None, log=lambda *a: None)
    E = np.asarray(dft["E"]["up"], float) + dft["meta"]["efermi"] + shift
    k = np.asarray(dft["kcart"], float)
    nk, nb = E.shape
    th = 0.3 * np.arange(nb)[None, :] + 0.05 * np.arange(nk)[:, None]
    sx, sy, sz = 0.6 * np.sin(th), 0.8 * np.sin(th), np.cos(th)
    if pair:
        for s in (sx, sy, sz):
            s[:, 1] = -s[:, 0]
        E[:, 1] = E[:, 0] + 0.002
    files = {"qe_spin": filband(k, E, "{:9.3f}")}
    for i, s in enumerate((sx, sy, sz), 1):
        if drop != i:
            files[f"qe_spin.{i}"] = filband(k, s / 2, "{:9.4f}")          # bands.x writes <S> = <sigma> / 2
    return files


def ex(name, *parts):
    return os.path.join(_paths.example_dir(name), *parts)


# ------------------------------------------------------------------------------------------- archives
def test_plain_zip_reads_like_the_files(tmp_path):
    from skfitter.cli import load_config
    z = write_zip(tmp_path / "hbn.zip", {n: ex("hbn-valley", n) for n in
                                         ("qe_bands.xml", "qe_bands.in", "qe_scf.out", "qe_projwfc_up")})
    p = tmp_path / "c.toml"
    p.write_text(HBN.format(dft='archive = "hbn.zip"'), encoding="utf-8")
    c = load_config(str(p))
    assert set(c["sources"]) == {"qe_xml", "qe_bands_in", "qe_scf", "qe_projwfc"}
    assert all(".dft_archive" in v for v in c["sources"].values())
    assert c["archives"]["dft"]["members"]["xml"] == "qe_bands.xml"
    code, out = run("info", str(p))
    assert code == 0 and "Archive   [dft] hbn.zip" in out and "projections yes" in out
    before = os.stat(c["sources"]["qe_xml"]).st_mtime_ns
    load_config(str(p))                                         # unpacked once: the cache is reused
    assert os.stat(c["sources"]["qe_xml"]).st_mtime_ns == before
    assert os.path.basename(z) == "hbn.zip"


def test_prayoga_download_with_inner_run_zip_and_spin(tmp_path):
    """PRAYOGA's 'all results' zip: <seed>_ files under results/, and <seed>_qe_run.zip (QE's own names, the raw
    bands.x spin files) inside; the top-level copy of a file wins over the inner one."""
    from skfitter.cli import load_config
    inner = {"qe_bands.xml": ex("iron-soc-qe", "qe_bands.xml"), "scf.in": b"&control\n/\n", **fake_spin("iron-soc-qe")}
    files = {f"results/fe_{n}": ex("iron-soc-qe", n) for n in ("qe_bands.xml", "qe_bands.in", "qe_scf.out",
                                                               "qe_projwfc_up")}
    files["results/fe_qe_run.zip"] = inner
    files["results/fe_qe_density.zip"] = {"x.save/charge-density.dat": b"0"}
    write_zip(tmp_path / "Fe-Run.zip", files)
    p = tmp_path / "c.toml"
    p.write_text(FE.format(dft='archive = "Fe-Run.zip"\nspin = true'), encoding="utf-8")
    c = load_config(str(p))
    mem = c["archives"]["dft"]["members"]
    assert mem["xml"] == "results/fe_qe_bands.xml"
    assert mem["spin"] == "results/fe_qe_run.zip/qe_spin"
    assert c["spin"]["code"] == "espresso" and os.path.isfile(c["spin"]["path"] + ".3")
    code, out = run("info", str(p))
    assert code == 0
    line = next(ln for ln in out.splitlines() if ln.startswith("Spin"))
    assert "espresso" in line and "degenerate pairs" in line


def test_two_runs_in_one_download_named_members(tmp_path):
    """A PRAYOGA download of a run made "From this SCF" holds both runs under one prefix: the second run's files carry
    a hash in front (dc3290_<seed>_qe_bands.xml) and both inner run zips hold a qe_spin. SKFitter refuses to guess;
    naming the members (xml = ..., spin = "inner.zip/qe_spin") picks the run."""
    from skfitter.cli import ConfigError, load_config
    inner = {"qe_bands.xml": ex("iron-soc-qe", "qe_bands.xml"), **fake_spin("iron-soc-qe")}
    files = {f"results/fe_{n}": ex("iron-soc-qe", n) for n in ("qe_bands.xml", "qe_bands.in", "qe_scf.out")}
    files.update({f"results/dc3290_fe_{n}": ex("iron-soc-qe", n) for n in ("qe_bands.xml", "qe_bands.in", "qe_scf.out")})
    files["results/fe_qe_run.zip"] = inner
    files["results/49c372_fe_qe_run.zip"] = dict(inner)
    write_zip(tmp_path / "Two.zip", files)
    p = tmp_path / "c.toml"
    p.write_text(FE.format(dft='archive = "Two.zip"\nspin = true'), encoding="utf-8")
    with pytest.raises(ConfigError, match="more than one candidate for xml"):
        load_config(str(p))
    p.write_text(FE.format(dft='archive = "Two.zip"\nxml = "results/dc3290_fe_qe_bands.xml"\n'
                               'bands_in = "results/dc3290_fe_qe_bands.in"\nscf = "results/dc3290_fe_qe_scf.out"\n'
                               'spin = true'), encoding="utf-8")
    with pytest.raises(ConfigError, match="spin"):
        load_config(str(p))                                     # two qe_spin: still ambiguous
    p.write_text(FE.format(dft='archive = "Two.zip"\nxml = "results/dc3290_fe_qe_bands.xml"\n'
                               'bands_in = "results/dc3290_fe_qe_bands.in"\nscf = "results/dc3290_fe_qe_scf.out"\n'
                               'spin = "results/49c372_fe_qe_run.zip/qe_spin"'), encoding="utf-8")
    c = load_config(str(p))
    mem = c["archives"]["dft"]["members"]
    assert mem["xml"] == "results/dc3290_fe_qe_bands.xml"
    assert mem["spin"] == "results/49c372_fe_qe_run.zip/qe_spin"
    assert c["spin"]["code"] == "espresso" and os.path.isfile(c["spin"]["path"] + ".1")


def test_missing_and_ambiguous_files(tmp_path):
    from skfitter.cli import ConfigError, load_config
    p = tmp_path / "c.toml"
    write_zip(tmp_path / "a.zip", {"qe_scf.out": ex("hbn-valley", "qe_scf.out")})
    p.write_text(HBN.format(dft='archive = "a.zip"'), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"lacks the pw.x XML.*it holds: qe_scf.out"):
        load_config(str(p))
    xml = ex("hbn-valley", "qe_bands.xml")
    write_zip(tmp_path / "b.zip", {"one_qe_bands.xml": xml, "two_qe_bands.xml": xml})
    p.write_text(HBN.format(dft='archive = "b.zip"'), encoding="utf-8")
    with pytest.raises(ConfigError, match="more than one candidate for xml"):
        load_config(str(p))
    p.write_text(HBN.format(dft='archive = "b.zip"\nxml = "two_qe_bands.xml"'), encoding="utf-8")
    assert load_config(str(p))["archives"]["dft"]["members"]["xml"] == "two_qe_bands.xml"
    p.write_text(HBN.format(dft='archive = "b.zip"\nxml = "three_qe_bands.xml"'), encoding="utf-8")
    with pytest.raises(ConfigError, match="no such file"):
        load_config(str(p))
    p.write_text(HBN.format(dft='archive = "b.zip"\nxml = "one_qe_bands.xml"\nspin = true'), encoding="utf-8")
    with pytest.raises(ConfigError, match="bands.x spin files"):
        load_config(str(p))
    write_zip(tmp_path / "c.zip", {"qe_bands.xml": xml, **fake_spin("hbn-valley", drop=3)})
    p.write_text(HBN.format(dft='archive = "c.zip"\nspin = true'), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"without qe_spin.3"):
        load_config(str(p))
    (tmp_path / "bad.zip").write_bytes(b"not a zip")
    p.write_text(HBN.format(dft='archive = "bad.zip"'), encoding="utf-8")
    with pytest.raises(ConfigError, match="not a readable zip"):
        load_config(str(p))
    p.write_text(HBN.format(dft='archive = "a.zip"').replace('code = "espresso"', 'code = "vasp"'), encoding="utf-8")
    with pytest.raises(ConfigError, match="lacks vasprun.xml"):
        load_config(str(p))


def test_extra_section_from_an_archive(tmp_path):
    from skfitter.cli import load_config
    write_zip(tmp_path / "grid.zip", {"results/g_qe_bands.xml": ex("hbn-valley", "qe_bands.xml"),
                                      "results/g_qe_projwfc_up": ex("hbn-valley", "qe_projwfc_up"),
                                      "results/g_qe_run.zip": fake_spin("hbn-valley")})
    d = _paths.example_dir("hbn-valley").replace("\\", "/")
    p = tmp_path / "c.toml"
    p.write_text(HBN.format(dft=f'xml = "{d}/qe_bands.xml"').replace(
        "[model]", '[dft.extra]\narchive = "grid.zip"\nspin = true\nholdout = 0.2\n\n[model]'), encoding="utf-8")
    c = load_config(str(p))
    e = c["cfg"]["extra_data"]
    assert e["holdout"] == 0.2 and e["xml"].endswith("qe_bands.xml") and e["projwfc"].endswith("qe_projwfc_up")
    assert os.path.isfile(e["spin"] + ".1")
    assert c["archives"]["extra"]["members"]["projwfc"] == "results/g_qe_projwfc_up"


# ------------------------------------------------------------------------------------------- spin texture
def test_qe_reader_pairs_and_check(tmp_path):
    from skfitter import spin_texture as S
    from skfitter import workflow as J
    for n, b in fake_spin("iron-soc-qe", pair=True).items():
        (tmp_path / n).write_bytes(b)
    st = S.read_qe(str(tmp_path / "qe_spin"))
    nk, nb = st["sx"].shape
    assert np.allclose(np.sqrt(st["sx"] ** 2 + st["sy"] ** 2 + st["sz"] ** 2), 1.0, atol=2e-3)
    assert st["pairs"][:, :2].all() and st["pairs"].mean() < 0.5     # the made-up pair, little else
    d = _paths.example_dir("iron-soc-qe")
    dft = J.load_dft_espresso(os.path.join(d, "qe_bands.xml"), None, os.path.join(d, "qe_scf.out"), None,
                              log=lambda *a: None)
    E = np.asarray(dft["E"]["up"]) + dft["meta"]["efermi"]
    E[:, 1] = E[:, 0] + 0.002
    S.check_against(st, E)
    with pytest.raises(S.SpinError, match="differ from the bands run"):
        S.check_against(st, E + 0.1)
    with pytest.raises(S.SpinError, match="k-points"):
        S.check_against(st, E[:-1])
    sm = S.summary(st, dft["meta"]["efermi"])
    assert (sm["kpoints"], sm["bands"]) == (nk, nb) and 0 < sm["pairs_share"] < 0.5


def test_filband_format():
    from skfitter import spin_texture as S
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "f")
        with open(p, "w") as fh:
            fh.write(" &plot nbnd=   3, nks=     2 /\n   0.000000  0.000000  0.000000\n-112.345-101.002   3.500\n"
                     "   0.500000  0.000000  0.000000\n  -1.000   0.000   2.000\n")
        k, v = S.read_filband(p)
        assert v.shape == (2, 3) and list(v[0]) == [-112.345, -101.002, 3.5] and list(k[1]) == [0.5, 0, 0]
        with open(p, "w") as fh:
            fh.write("nothing here\n")
        with pytest.raises(S.SpinError, match="not a bands.x file"):
            S.read_filband(p)


def test_vasp_projected_magnetisation():
    """<sigma> = sum of m over ions and orbitals / sum of the weights; per-ion m kept; states mostly outside the
    spheres get NaN."""
    from skfitter import spin_texture as S
    nk, nb, ni, no = 3, 4, 2, 9
    w = np.full((nk, nb, ni, no), 0.05)
    m = np.zeros((nk, nb, ni, no, 3))
    m[..., 2] = 0.04                                   # 80% polarised along z
    m[:, :, 1, :, 0] = 0.03                            # ion 2 also along x
    w[:, 3] = 0.001                                    # band 4: nearly no weight in the spheres
    st = S.from_vasp_arrays(w, m, np.zeros((nk, nb)), np.zeros((nk, 3)))
    assert np.allclose(st["sz"][:, :3], 0.8) and np.allclose(st["sx"][:, :3], 0.3)
    assert np.isnan(st["sz"][:, 3]).all()
    assert st["site"].shape == (nk, nb, ni, 3) and np.allclose(st["site"][0, 0, 1], [0.27, 0, 0.36])
    assert st["kpoint_units"] == "fractional"


def test_kpoints_rebuilt_from_vasprun(tmp_path):
    """A VASP band run without its KPOINTS: the line-mode path from vasprun.xml (points per segment, each segment's
    first and last k-point; Γ labelled, other corners K1, K2, ...)."""
    from skfitter import dft_archive as A
    from skfitter.workflow import parse_kpoints_file
    ks = [(0, 0, 0), (0.5, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0)]
    pts = []
    for a, b in ((ks[0], ks[1]), (ks[2], ks[3])):
        for t in np.linspace(0, 1, 4):
            pts.append(np.array(a) + t * (np.array(b) - np.array(a)))
    xml = ('<modeling><kpoints><generation param="listgenerated"><i name="divisions" type="int"> 4 </i></generation>'
           '<varray name="kpointlist">' + "".join(f"<v> {p[0]} {p[1]} {p[2]} </v>" for p in pts)
           + "</varray></kpoints></modeling>")
    (tmp_path / "vasprun.xml").write_text(xml)
    out = A.kpoints_from_vasprun(str(tmp_path / "vasprun.xml"), str(tmp_path / "KPOINTS"))
    text = open(out, encoding="utf-8").read()
    assert "Line-mode" in text and text.count("Γ") == 1 and "K1" in text and "K2" in text
    kp = parse_kpoints_file(out)
    assert kp["npts"] == 4 and len(kp["segments"]) == 2
    (tmp_path / "v2.xml").write_text(xml.replace("listgenerated", "Gamma"))
    with pytest.raises(A.ArchiveError, match="not a line-mode"):
        A.kpoints_from_vasprun(str(tmp_path / "v2.xml"), str(tmp_path / "K2"))


def test_spin_fit_keys_and_attach(tmp_path):
    """[fit] spin_weight / spin_window reach the fit options; [dft] spin is attached to the fitter (checked against
    the bands) by build_fitter."""
    from skfitter import cli
    for n, b in fake_spin("iron-soc-qe").items():
        (tmp_path / n).write_bytes(b)
    d = _paths.example_dir("iron-soc-qe").replace("\\", "/")
    p = tmp_path / "c.toml"
    p.write_text(FE.format(dft=f'xml = "{d}/qe_bands.xml"\nbands_in = "{d}/qe_bands.in"\nscf = "{d}/qe_scf.out"\n'
                               f'spin = "qe_spin"') + "\n[fit]\nspin_weight = 5\nspin_window = 0.3\n", encoding="utf-8")
    c = cli.load_config(str(p))
    assert c["opts"]["spin_weight"] == 5 and c["opts"]["spin_window"] == 0.3
    assert c["cfg"]["spin_data"]["path"].endswith("qe_spin")
    cli._project(c, lambda *a: None)
    f = cli._fitter(c, lambda *a: None)
    assert "path" in f.spin_targets and f.spin_targets["path"]["S"].shape[1] == len(f.target_indices)
    rep = f.spin_error_report(params={k: 0.1 for k in f._get_param_keys()})
    assert "path" in rep


def test_projwfc_twin_only_when_present(tmp_path):
    """A named *_up projwfc brings its *_down twin only if the archive has it (SOC runs have *_up alone)."""
    from skfitter.dft_archive import _projwfc_twin
    for members, expect in ((["r/x_projwfc_up"], None), (["r/x_projwfc_up", "r/x_projwfc_down"], "r/x_projwfc_down")):
        zp = tmp_path / f"a{len(members)}.zip"
        with zipfile.ZipFile(zp, "w") as z:
            for m in members:
                z.writestr(m, "x")
        assert _projwfc_twin(str(zp), {"projwfc": "r/x_projwfc_up"}).get("projwfc_down") == expect
