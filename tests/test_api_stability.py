# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""API stability: the names other programs import from SKFitter exist with the call signatures they use.

PRAYOGA's web server drives SKFitter through skfitter.workflow (as ``J``), skfitter.structure
(as ``S``), skfitter.core, skfitter.model, skfitter.wannier and skfitter.confidence. A rename or a changed signature
here breaks them silently until a job runs; this test catches it before a release tag. When a name is changed on
purpose, change it here and say so in the CHANGELOG (PRAYOGA pins SKFitter by tag).
"""
import inspect

import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs scipy and pymatgen")

# skfitter.workflow: what PRAYOGA's server (products/skfitter.py, api/skfitter.py) uses, and the 1.1 tools it will offer
WORKFLOW = """
    AXIS CAT Cancelled DEFAULT_FIT_OPTS DFT_CODES DFT_CODE_NAMES FAMILY_COLOR FAMILY_LABEL FILE_LABELS
    FIT_FILE_SUFFIXES INK ORBITAL_LAYOUT ORBITAL_TIPS PRESETS PROJECT_FILES REQUIRED_FILES SEQ_BLUE SEQ_CMAP
    MIN_MODEL_WEIGHT _spin_title all_dft_bands band_segments basis_size blend_colors build_fitter captured
    compute_path_axis default_initials default_orbitals describe_fitter dft_window fitter_source_kwargs
    free_parameter_rows get_skfitter is_rare_earth kpath_fractional kpath_points load_fit_job magnetic_possible
    model_env nearest_kpoint orbital_character orbital_warning param_group prepare_project project_sources
    projection_weights property_label property_tag run_fit_job run_property sk_tables suggest_orbitals
    validate_orbital_config update_sidecar read_sidecar starting_values fit_rmse default_bound default_initial
    config_from_settings param_group config_signature MODEL_OPTIONS site_class_rows site_class_lines
    moment_advice fitter_moment_advice advice_lines exchange_lines magnetic_from_moments magnetic_possible
    model_magnetic dft_window
    fit_report suggest spin_bands confidence at_bounds
    error_report load_dft_espresso sidecar_path
""".split()
STRUCTURE = ["neighbour_view", "param_map", "structure_view"]
CORE = ["SKFitter", "normalise_extra_sites", "migrate_legacy_keys", "has_legacy_hoppings", "convert_legacy_hoppings",
        "neighbour_pairs", "pair_shell_distances", "exchange_key", "parse_integral_key", "shell_index",
        # 1.1.1: site classes with moments, exchange per class
        "magnetic_site_classes", "snap_moments", "class_exchange_key", "global_exchange_key", "expand_global_exchange",
        "normalise_site_classes", "normalise_exchange", "read_vasp_outcar_moments", "DEFAULT_MOMENT_TOL",
        "SITE_CLASS_MODES", "EXCHANGE_MODES", "check_soc_orbitals", "stoner_key", "stoner_global_key",
        "magnetism_from_moments", "MAGNETIC_MOMENT_MIN", "soc_key",
        # 1.1.5: prayoga_tb.orbitals (f-shell L matrices)
        "angular_momentum_matrices"]
# SKFitter methods used by PRAYOGA (prayoga_tb/sk.py on a SKFitter made with __new__, the server) and the CLI
SKFITTER_METHODS = ["convert_legacy_params", "build_hamiltonian", "_get_param_keys", "_get_submatrix_hopping",
                    "_pair_shells", "_kpath_pieces", "_get_kpath_segments", "split_start", "load_optimised_params",
                    "read_param_file", "site_class_table", "class_moments", "class_start",
                    "_compute_tb_bands", "_param_vec_to_dict", "shell_start_from_decay", "exchange_table",
                    "stoner_class_deltas", "set_exchange", "align_saved_settings", "_onsite_static_matrices",
                    "_fast_H_S", "_fast_bands",
                    # 1.1.5: PRAYOGA's spin-band view, fit summary and tools/qe_soc_metals
                    "_prepare_fast_model", "_model_spins", "_spin_degenerate_factor", "fit_error_report",
                    "_symmetry_k_indices"]
# class attributes PRAYOGA reads (prayoga_tb.sk: SUB_ORBITALS[sub]["dim"], FAMILY_MAP[sub]; the server's SOC check)
SKFITTER_CLASS_ATTRS = ["FAMILY_MAP", "SUB_ORBITALS"]
# skfitter.spin_texture: the server reads an uploaded bands.x spin texture with it
SPIN_TEXTURE = ["SpinError", "read_qe", "check_against", "summary"]
PARAMS = ["bundled_sets", "all_sets", "model_environment", "summary", "load_file", "save_file", "starting_values", "preview",
          "import_files", "empty_set", "edit_onsite", "ParamSetError", "Z_OF"]
MODEL = ["SKModel", "TBModel", "load_model", "model_from_dict", "MODEL_SUFFIX", "SK_FORMAT", "TB_FORMAT"]
WANNIER = ["export", "read_hr", "write_hr", "write_tb", "write_centres", "write_npz", "write_report", "compare_bands",
           # 1.1.4: S9 export mesh, S10 even Fermi grid
           "kernel_of", "hr_blocks", "band_rms_near_fermi", "auto_blocks", "default_mesh", "periodic_axes",
           "periodic_mesh", "AUTO_MESHES", "uniform_energies", "run_wannierberri", "wannierberri_status"]
CONFIDENCE = ["report", "summary_lines", "fitter_bands", "dft_states"]

# keyword parameters the callers pass (a subset: new ones may be added, these must stay)
SIGNATURES = {
    ("workflow", "build_fitter"): ["cfg", "project_dir"],
    ("workflow", "run_fit_job"): ["cfg", "opts", "initial", "bounds", "project_dir", "seed", "progress", "metric",
                                  "cancelled", "log", "dft"],
    ("workflow", "load_fit_job"): ["cfg", "project_dir", "seed", "strict", "log"],
    ("workflow", "suggest_orbitals"): ["dft", "indices", "orbital_config", "cutoff", "fermi_weight", "fermi_window",
                                       "electrons_per_state", "min_model_weight", "projected_shells", "extra_sites"],
    ("structure", "neighbour_view"): ["meta", "cfg"],
    ("core", "SKFitter"): ["site_classes", "exchange", "moment_tol", "site_moments", "moment_signs", "extra_sites",
                           "stoner_orbitals"],
    ("core", "check_soc_orbitals"): ["soc_orbitals"],
    ("core", "expand_global_exchange"): ["values", "keys"],
    ("core", "SKFitter.shell_start_from_decay"): ["params", "fixed_eta"],
    ("core", "SKFitter.load_optimised_params"): ["param_file", "strict"],
    ("core", "SKFitter.class_start"): ["params"],
    ("core", "SKFitter.build_hamiltonian"): ["k_vec", "sk_params", "onsite_only"],
    ("core", "SKFitter.set_exchange"): ["exchange", "class_moments"],
    ("workflow", "dft_window"): ["dft", "include_soc", "n_below", "n_above", "cfg"],
    ("workflow", "magnetic_from_moments"): ["meta"],
    ("core", "magnetic_site_classes"): ["structure", "moments", "symprec", "moment_tol"],
    ("workflow", "update_sidecar"): ["project_dir", "seed"],
    # 1.1.5: further names PRAYOGA calls
    ("workflow", "load_dft_espresso"): ["xml_path", "bands_input", "scf_path", "projwfc_path", "log"],
    ("workflow", "sidecar_path"): ["project_dir", "seed"],
    ("workflow", "error_report"): ["fitter"],
    ("core", "check_soc_orbitals"): ["soc_orbitals", "orbital_config", "family_map"],
    ("core", "SKFitter.fit_error_report"): ["fermi_window"],
    ("core", "SKFitter._model_spins"): ["params", "phase"],
    ("core", "SKFitter._spin_degenerate_factor"): ["w"],
    ("spin_texture", "read_qe"): ["energies_path"],
    ("spin_texture", "check_against"): ["st", "energies_eV"],
    ("spin_texture", "summary"): ["st", "fermi_eV"],
    # 1.1.4 (S8): what the command line shows, for front ends
    ("workflow", "fit_report"): ["fitter", "result", "wall", "name"],
    ("workflow", "suggest"): ["cfg", "dft", "project_dir", "opts", "bands", "cutoff", "projwfc", "log"],
    ("workflow", "spin_bands"): ["fitter", "dft"],
    ("workflow", "confidence"): ["fitter", "dft", "extra_dft", "project_dir", "name", "window", "erange", "tail_mesh"],
    ("wannier", "export"): ["fitter", "directory", "seed", "mesh", "formats", "tol", "log"],
    ("wannier", "periodic_mesh"): ["kernel", "mesh"],
    ("wannier", "uniform_energies"): ["E", "max_points"],
    ("wannier", "run_wannierberri"): ["npz", "workdir", "nk", "efermi", "ahc", "spin", "nkfft"],
    ("params", "all_sets"): ["enabled_only"],
    # PRAYOGA phase-b-labels (92e9e8e)
    ("core", "parse_integral_key"): ["key"],
    ("core", "shell_index"): ["shells", "r"],
    ("params", "model_environment"): ["lattice", "symbols", "frac", "eq_map", "orbital_config", "d0", "n_neighbors",
                                      "fit_eta", "fixed_eta", "non_orthogonal", "centres", "hopping_mode",
                                      "shell_distances", "pair_shells"],
    ("params", "starting_values"): ["data", "env", "keys", "fallback_initial", "fallback_bounds", "nist_atoms",
                                    "below_ef"],
}


def _mods():
    from skfitter import confidence, core, model, params, spin_texture, structure, wannier, workflow
    return {"workflow": workflow, "structure": structure, "core": core, "model": model, "wannier": wannier,
            "confidence": confidence, "params": params, "spin_texture": spin_texture}


@pytest.mark.parametrize("module, names", [("workflow", WORKFLOW), ("structure", STRUCTURE), ("core", CORE),
                                           ("model", MODEL), ("wannier", WANNIER), ("confidence", CONFIDENCE),
                                           ("params", PARAMS), ("spin_texture", SPIN_TEXTURE)])
def test_names_exist(module, names):
    mod = _mods()[module]
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"skfitter.{module} lost {missing}"


def test_skfitter_methods():
    from skfitter.core import SKFitter
    assert not [n for n in SKFITTER_METHODS if not callable(getattr(SKFitter, n, None))]
    assert _mods()["model"].SKModel.from_fitter
    assert not [n for n in SKFITTER_CLASS_ATTRS if not isinstance(getattr(SKFitter, n, None), dict)]
    assert all(isinstance(v["dim"], int) for v in SKFitter.SUB_ORBITALS.values())
    assert all(sub in SKFitter.FAMILY_MAP for sub in SKFitter.SUB_ORBITALS)


def test_spin_band_view_internals(tmp_path):
    """PRAYOGA's spin-band view on a spin-orbit model: the fast model's D, N and phase_full, _model_spins(params,
    phase) -> (all energies, <sigma> of the target bands), _spin_degenerate_factor(energies), target_dft_bands / target_tb_band_indices, and
    fit_error_report(fermi_window=)['near_fermi'] (graphene example, its reference fit)."""
    import shutil

    import numpy as np
    from skfitter import cli
    d = tmp_path / "graphene"
    shutil.copytree(_paths.ROOT + "/examples/graphene", d)
    (d / "out").mkdir()
    shutil.copy(d / "reference" / "graphene_fit.json", d / "out" / "graphene_fit.json")
    conf = cli.load_config(str(d / "skfitter.toml"))
    f = cli._load_fit(conf, cli._quiet)["fitter"]
    fm = f._prepare_fast_model()
    assert fm["D"] == 2 * fm["N"] and "phase_full" in fm
    w, sm = f._model_spins(f.opt_params, fm["phase_full"])
    w, sm, n_t = np.asarray(w), np.asarray(sm), len(list(f.target_tb_band_indices))
    assert w.shape == (len(f.kpoints), fm["D"])                     # all eigenvalues
    assert sm.shape == (len(f.kpoints), n_t, 3)                     # <sigma> of the target bands
    assert np.asarray(f._spin_degenerate_factor(w)).shape == sm.shape[:2]
    assert np.asarray(f.target_dft_bands).shape[1] == len(list(f.target_tb_band_indices))
    assert np.isfinite(float(f.fit_error_report(fermi_window=1.0)["near_fermi"]))


@pytest.mark.parametrize("where, params", list(SIGNATURES.items()))
def test_signatures(where, params):
    module, name = where
    obj = _mods()[module]
    for part in name.split("."):                       # e.g. SKFitter.class_start
        obj = getattr(obj, part)
    sig = inspect.signature(obj)
    lost = [p for p in params if p not in sig.parameters]
    assert not lost, f"skfitter.{module}.{name} lost parameter(s) {lost}"


def test_fit_options_and_project_files():
    """The fit options (with defaults) and project-file roles the server validates against; overlap_floor and
    tolerance are optional (no default entry)."""
    from skfitter import workflow as J
    opts = J.DEFAULT_FIT_OPTS
    for key in ("fermi_weight", "fermi_window", "gap_weight", "gap_window", "spin_weight", "spin_window"):
        assert key in opts, key
    assert isinstance(J.PROJECT_FILES, (dict, list, tuple)) and J.PROJECT_FILES


def test_no_transport_in_skfitter():
    """SKFitter 1.1 ships the properties of the released version: Boltzmann and hopping transport live in PRAYOGA
    Properties, not here (no boltzmann family, no ``skfitter transport`` command)."""
    from skfitter import properties as P
    from skfitter.cli import COMMANDS
    assert not P.calculators("boltzmann")
    assert "transport" not in COMMANDS
    with pytest.raises(ImportError):
        import skfitter.properties.boltzmann  # noqa: F401


def test_skfitter_made_with_new():
    """prayoga_tb.sk builds an SKFitter with object.__new__ and sets these attributes only (no site_classes /
    exchange): on-site blocks from build_hamiltonian, hoppings from _get_submatrix_hopping. A per-class exchange
    (delta_spin_orbit<n>_* keys) must still be applied, read from the parameter names."""
    import numpy as np
    from pymatgen.core import Lattice, Structure
    from skfitter.core import SKFitter
    f = object.__new__(SKFitter)
    f.structure = Structure(Lattice.cubic(3.0), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    f.site_orbitals = [["s"], ["s"]]
    f.site_offsets, f.site_dims, f.base_dim, f.total_dim = [0, 1], [1, 1], 2, 4
    f.eq_site_map = [0, 1]                       # two classes (e.g. a ferrimagnet's sublattices)
    f.soc, f.is_magnetic, f.non_orthogonal = False, True, False
    f.n_neighbors, f.d0, f.hopping_mode, f.shell_distances = 1, 2.598, "decay", []
    f.pair_shells, f.cutoff_radius = {"Fe-Fe": [2.598]}, 2.7
    f.site_moment_signs, f.site_moment_dirs = [1, -1], None
    f.neighbor_list, f.onsite_mix_terms, f.soc_orbitals = [], None, None
    p = {"e_orbit0_Fe_s": 0.0, "e_orbit1_Fe_s": 0.0, "delta_spin_orbit0_Fe_s": 2.0, "delta_spin_orbit1_Fe_s": 1.0}
    e = np.linalg.eigvalsh(f.build_hamiltonian(np.zeros(3), p))
    assert np.allclose(e, [-1.0, -0.5, 0.5, 1.0])
    h = f._get_submatrix_hopping("Fe", "s", "Fe", "s", np.array([1.5, 1.5, 1.5]), {"v_Fe_s-Fe_s_sss_0": -1.0,
                                                                                    "eta_Fe_s-Fe_s_sss": 2.0})
    assert h.shape == (1, 1)


def test_integral_keys_and_shell_index():
    """PRAYOGA's web labels parse integral names with core.parse_integral_key and mirror core.shell_index (the shell of
    a bond = the nearest shell distance of its element pair): pin both."""
    from skfitter.core import SKFitter, parse_integral_key, shell_index
    assert parse_integral_key("v_Ni_s-O_p_sps_1") == {"pre": "v", "el1": "Ni", "tag1": "s", "el2": "O", "tag2": "p",
                                                      "label": "sps", "shell": 1, "btype": "Ni_s-O_p_sps",
                                                      "pair": "Ni-O"}
    k = parse_integral_key("s_Ni_deg-Ni_dt2g_dds_0")
    assert (k["pre"], k["tag1"], k["tag2"], k["shell"], k["pair"]) == ("s", "deg", "dt2g", 0, "Ni-Ni")
    assert parse_integral_key("e_orbit0_Ni_s") is None
    shells = [2.0, 2.9, 3.5]
    assert shell_index(shells, 2.0004) == (0, 2.0)
    assert shell_index(shells, 2.95) == (1, 2.9)            # nearest shell, no tolerance window
    assert shell_index(shells, 4.2) == (2, 3.5)             # beyond the last shell: the last one
    for m in ("_compute_tb_bands", "_param_vec_to_dict"):
        assert list(inspect.signature(getattr(SKFitter, m)).parameters)[1:] == (["params"] if m == "_compute_tb_bands"
                                                                                else ["param_vec"])


def test_exchange_modes_and_model_options():
    from skfitter import core, workflow
    assert core.EXCHANGE_MODES == ("global", "class", "stoner") and core.SITE_CLASS_MODES == ("structure", "magnetic")
    assert core.normalise_exchange("Stoner") == "stoner" and core.normalise_site_classes(None) == "structure"
    assert core.global_exchange_key("delta_spin_orbit8_Ni_d_eg") == "delta_spin_Ni_d_eg"
    assert core.stoner_global_key("I_Ni_d_eg") == "delta_spin_Ni_d_eg"
    for k in ("site_classes", "exchange", "moment_tol", "site_moments", "stoner_orbitals"):
        assert k in workflow.MODEL_OPTIONS, k
    assert "stoner" in workflow.MODEL_OPTIONS["exchange"]["values"]


def test_class_start_file_settings_keys():
    """PRAYOGA's class-start file (<seed>_classes_fit.json): the saved fit's settings with this model's site_classes /
    exchange / site_class_map / moment_tol (hopping_mode kept) and the parameters filled by class_start; SKFitter's
    strict load_optimised_params must accept it. Also the fitter attributes and describe_fitter keys PRAYOGA reads."""
    import json
    import os
    import tempfile
    import _paths as P
    ref = os.path.join(P.ROOT, "examples", "mnte", "reference", "mnte_fit.json")
    if not os.path.isfile(ref):
        pytest.skip("examples/mnte not available")
    import _examples_structure as X
    from skfitter import workflow as J
    from skfitter.core import SKFitter
    cfg = {**X.cfg("mnte-qe"), "orbital_config": {"Mn": ["s", "dz2", "d_e1", "d_e2"], "Te": ["pz", "pxy"]},
           "magnetic_orbitals": {"Mn": ["dz2", "d_e1", "d_e2"]}, "n_bands_below": 22, "n_bands_above": 8,
           "n_neighbors": 5, "hopping_mode": "shell", "fit_eta": False, "fixed_eta": 2.5, "include_soc": False,
           "site_classes": "magnetic", "exchange": "class", "site_moments": [4.5, -3.5, 0.0, 0.0]}
    f = X.fitter("mnte-qe", cfg)
    assert f.site_classes == "magnetic" and f.exchange == "class"
    info = J.describe_fitter(f)["info"]
    assert info["exchange"] == "class" and info["site_classes"]
    snap = f._settings_snapshot()
    keys = ("site_classes", "exchange", "site_class_map", "moment_tol", "hopping_mode")
    assert all(k in snap for k in keys)
    saved, metrics, settings = SKFitter.read_param_file(ref)
    settings = {**settings, **{k: snap[k] for k in keys}}
    params = {**saved, **f.class_start(saved)}
    path = os.path.join(tempfile.mkdtemp(), "mnte_classes_fit.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"metrics": metrics, "settings": settings, "parameters": params}, fh)
    with J.captured(lambda *a, **k: None):
        assert f.load_optimised_params(param_file=path, strict=True, verbose=False)


def _stoner_mnte():
    import os
    import _paths as P
    ref = os.path.join(P.ROOT, "examples", "mnte", "reference", "mnte_fit.json")
    if not os.path.isfile(ref):
        pytest.skip("examples/mnte not available")
    import _examples_structure as X
    from skfitter.core import SKFitter
    cfg = {**X.cfg("mnte-qe"), "orbital_config": {"Mn": ["s", "dz2", "d_e1", "d_e2"], "Te": ["pz", "pxy"]},
           "magnetic_orbitals": {"Mn": ["dz2", "d_e1", "d_e2"]}, "n_bands_below": 22, "n_bands_above": 8,
           "n_neighbors": 5, "hopping_mode": "shell", "fit_eta": False, "fixed_eta": 2.5, "include_soc": False,
           "site_classes": "magnetic", "exchange": "stoner", "site_moments": [4.5, -3.5, 0.0, 0.0]}
    f = X.fitter("mnte-qe", cfg)
    saved = SKFitter.read_param_file(ref)[0]
    return f, {**saved, **f.class_start(saved)}


def test_stoner_derived_class_keys_and_lightweight_models():
    """What PRAYOGA's prayoga_tb.sk relies on (open issue S5): (1) a Stoner model's parameter dict (opt_params, as
    _param_vec_to_dict and fits write it) carries the derived per-class keys delta_spin_orbit<class>_<El>_<x> =
    I x |m_class|; (2) build_hamiltonian on an SKFitter made with __new__ and NO exchange attribute reads class mode
    from those keys; (3) the explicit interface set_exchange("stoner", class moments) gives the same H from the
    I_* keys alone."""
    import numpy as np
    from skfitter.core import SKFitter
    f, p = _stoner_mnte()
    pv = f._param_vec_to_dict(np.array([p[k] for k in f._get_param_keys()]))
    for n, m in ((0, 4.5), (1, 3.5)):
        for x in ("dz2", "d_e1", "d_e2"):
            assert pv[f"delta_spin_orbit{n}_Mn_{x}"] == pytest.approx(m * pv[f"I_Mn_{x}"])
    H = f.build_hamiltonian(np.zeros(3), pv, onsite_only=True)

    def light():
        g = object.__new__(SKFitter)
        for a in ("structure", "site_orbitals", "site_offsets", "site_dims", "base_dim", "total_dim", "eq_site_map",
                  "soc", "is_magnetic", "non_orthogonal", "n_neighbors", "d0", "hopping_mode", "site_moment_signs",
                  "magnetic_orbitals"):
            setattr(g, a, getattr(f, a))
        g.site_moment_dirs, g.neighbor_list, g.onsite_mix_terms, g.soc_orbitals = None, [], None, None
        return g
    g = light()
    assert not hasattr(g, "exchange")
    assert np.allclose(g.build_hamiltonian(np.zeros(3), pv), H, atol=1e-12)            # class mode from the keys
    only_i = {k: v for k, v in pv.items() if not k.startswith("delta_spin_orbit")}
    g2 = light().set_exchange("stoner", f.class_abs_moments)
    assert np.allclose(g2.build_hamiltonian(np.zeros(3), only_i), H, atol=1e-12)       # explicit interface
    from skfitter.model.sk import SKModel
    m = SKModel.from_dict(SKModel.from_fitter(f, params=only_i).to_dict())
    assert m.class_moments == {int(k): v for k, v in f.class_abs_moments.items()}


def test_magnetic_from_moments_helper():
    from skfitter import workflow as J
    meta = {"sites": [{"symbol": "Ni"}, {"symbol": "Ni"}, {"symbol": "O"}], "moments": [1.61, -1.61, 0.01],
            "magnetic": False, "soc": False}
    info = J.magnetic_from_moments(meta)
    assert info["kind"] == "compensated" and info["magnetic"] and info["elements"] == ["Ni"]
    assert info["text"] == "compensated (site moments ±1.61 μB, net 0.01)"
    for k in ("magnetic", "kind", "min", "max", "net", "sites", "elements", "text"):
        assert k in info
