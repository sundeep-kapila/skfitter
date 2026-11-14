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
    validate_orbital_config
""".split()
STRUCTURE = ["neighbour_view", "param_map", "structure_view"]
CORE = ["SKFitter", "normalise_extra_sites", "migrate_legacy_keys", "has_legacy_hoppings", "convert_legacy_hoppings"]
SKFITTER_METHODS = ["convert_legacy_params", "build_hamiltonian", "_get_param_keys"]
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
}


def _mods():
    from skfitter import confidence, core, model, structure, wannier, workflow
    return {"workflow": workflow, "structure": structure, "core": core, "model": model, "wannier": wannier,
            "confidence": confidence}


@pytest.mark.parametrize("module, names", [("workflow", WORKFLOW), ("structure", STRUCTURE), ("core", CORE),
                                           ("model", MODEL), ("wannier", WANNIER), ("confidence", CONFIDENCE)])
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
