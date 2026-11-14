"""API stability: the names other programs import from SKFitter exist with the call signatures they use.

PRAYOG-QP's web server and desktop program drive SKFitter through skfitter.workflow (as ``J``), skfitter.structure
(as ``S``), skfitter.core, skfitter.model, skfitter.wannier and skfitter.confidence. A rename or a changed signature
here breaks them silently until a job runs; this test catches it before a release tag. When a name is changed on
purpose, change it here and say so in the CHANGELOG (PRAYOG pins SKFitter by tag).
"""
import inspect

import pytest

import _paths

pytestmark = pytest.mark.skipif(not _paths.HAS_SCIENCE, reason="needs scipy and pymatgen")

# skfitter.workflow: what PRAYOG's server (products/skfitter.py, api/skfitter.py) uses, and the 1.1 tools it will offer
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
""".split()
STRUCTURE = ["neighbour_view", "param_map", "structure_view"]
CORE = ["SKFitter", "normalise_extra_sites", "migrate_legacy_keys", "has_legacy_hoppings", "convert_legacy_hoppings",
        "neighbour_pairs", "pair_shell_distances", "exchange_key", "parse_integral_key", "shell_index",
        # 1.1.1: site classes with moments, exchange per class
        "magnetic_site_classes", "snap_moments", "class_exchange_key", "global_exchange_key", "expand_global_exchange",
        "normalise_site_classes", "normalise_exchange", "read_vasp_outcar_moments", "DEFAULT_MOMENT_TOL",
        "SITE_CLASS_MODES", "EXCHANGE_MODES"]
# SKFitter methods used by PRAYOG (prayog_tb/sk.py on a SKFitter made with __new__, the server) and the CLI
SKFITTER_METHODS = ["convert_legacy_params", "build_hamiltonian", "_get_param_keys", "_get_submatrix_hopping",
                    "_pair_shells", "_kpath_pieces", "_get_kpath_segments", "split_start", "load_optimised_params",
                    "read_param_file", "site_class_table", "class_moments", "class_start",
                    "_compute_tb_bands", "_param_vec_to_dict"]
PARAMS = ["bundled_sets", "all_sets", "model_environment", "summary", "load_file", "save_file", "starting_values", "preview",
          "import_files", "empty_set", "edit_onsite", "ParamSetError", "Z_OF"]
MODEL = ["SKModel", "TBModel", "load_model", "model_from_dict", "MODEL_SUFFIX", "SK_FORMAT", "TB_FORMAT"]
WANNIER = ["export", "read_hr", "write_hr", "write_tb", "write_centres", "write_npz", "write_report", "compare_bands"]
CONFIDENCE = ["report", "summary_lines"]

# keyword parameters the callers pass (a subset: new ones may be added, these must stay)
SIGNATURES = {
    ("workflow", "build_fitter"): ["cfg", "project_dir"],
    ("workflow", "run_fit_job"): ["cfg", "opts", "initial", "bounds", "project_dir", "seed", "progress", "metric",
                                  "cancelled", "log", "dft"],
    ("workflow", "load_fit_job"): ["cfg", "project_dir", "seed", "strict", "log"],
    ("workflow", "suggest_orbitals"): ["dft", "indices", "orbital_config", "cutoff", "fermi_weight", "fermi_window",
                                       "electrons_per_state", "min_model_weight", "projected_shells", "extra_sites"],
    ("structure", "neighbour_view"): ["meta", "cfg"],
    ("core", "SKFitter"): ["site_classes", "exchange", "moment_tol", "site_moments", "moment_signs", "extra_sites"],
    ("core", "magnetic_site_classes"): ["structure", "moments", "symprec", "moment_tol"],
    ("workflow", "update_sidecar"): ["project_dir", "seed"],
    ("params", "all_sets"): ["enabled_only"],
    # PRAYOG phase-b-labels (92e9e8e)
    ("core", "parse_integral_key"): ["key"],
    ("core", "shell_index"): ["shells", "r"],
    ("params", "model_environment"): ["lattice", "symbols", "frac", "eq_map", "orbital_config", "d0", "n_neighbors",
                                      "fit_eta", "fixed_eta", "non_orthogonal", "centres", "hopping_mode",
                                      "shell_distances", "pair_shells"],
    ("params", "starting_values"): ["data", "env", "keys", "fallback_initial", "fallback_bounds", "nist_atoms",
                                    "below_ef"],
}


def _mods():
    from skfitter import confidence, core, model, params, structure, wannier, workflow
    return {"workflow": workflow, "structure": structure, "core": core, "model": model, "wannier": wannier,
            "confidence": confidence, "params": params}


@pytest.mark.parametrize("module, names", [("workflow", WORKFLOW), ("structure", STRUCTURE), ("core", CORE),
                                           ("model", MODEL), ("wannier", WANNIER), ("confidence", CONFIDENCE),
                                           ("params", PARAMS)])
def test_names_exist(module, names):
    mod = _mods()[module]
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"skfitter.{module} lost {missing}"


def test_skfitter_methods():
    from skfitter.core import SKFitter
    assert not [n for n in SKFITTER_METHODS if not callable(getattr(SKFitter, n, None))]
    assert _mods()["model"].SKModel.from_fitter


@pytest.mark.parametrize("where, params", list(SIGNATURES.items()))
def test_signatures(where, params):
    module, name = where
    sig = inspect.signature(getattr(_mods()[module], name))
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
    """SKFitter 1.1 ships the properties of the released version: Boltzmann and hopping transport live in PRAYOG
    Properties, not here (no boltzmann family, no ``skfitter transport`` command)."""
    from skfitter import properties as P
    from skfitter.cli import COMMANDS
    assert not P.calculators("boltzmann")
    assert "transport" not in COMMANDS
    with pytest.raises(ImportError):
        import skfitter.properties.boltzmann  # noqa: F401


def test_skfitter_made_with_new():
    """prayog_tb.sk builds an SKFitter with object.__new__ and sets these attributes only (no site_classes /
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
    """PRAYOG's web labels parse integral names with core.parse_integral_key and mirror core.shell_index (the shell of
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
