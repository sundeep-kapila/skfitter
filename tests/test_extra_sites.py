# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""SKFitter extra_sites: basis sites that are not atoms (an orbital in a vacancy, an empty sphere). hBN p_z plus a
p_z orbital at the hexagon centre: the site is added after the atoms, brings no electrons, gets its own on-site energy
and integrals, and decoupled it leaves the atoms' bands unchanged (fast model = reference Hamiltonian)."""
import unittest

import numpy as np

import _paths


@unittest.skipUnless(_paths.HAS_SCIENCE, "needs the science stack")
class ExtraSites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from _examples_structure import project as example_project
        from skfitter import workflow as J
        cls.J = J
        cls.sk = J.get_skfitter()
        cls.project, _ = example_project("hbn-valley")
        cls.src = J.fitter_source_kwargs(J.project_sources(cls.project))

    def _fitter(self, extra=None):
        orbs = {"B": ["pz"], "N": ["pz"]}
        if extra:
            orbs["X"] = ["pz"]
        return self.sk.SKFitter(**self.src, orbital_config=orbs, n_bands_below=1, n_bands_above=1, n_neighbors=2,
                                fit_eta=False, fixed_eta=2.5, hopping_mode="shell", extra_sites=extra)

    def test_site_parameters_and_electrons(self):
        f0 = self._fitter()
        f = self._fitter({"X": [[0.0, 0.0, float(f0.structure.frac_coords[0, 2])]]})      # the hexagon centre
        self.assertEqual(f.spacegroup, f0.spacegroup)
        self.assertEqual(len(f.structure), len(f0.structure) + 1)
        self.assertEqual(f.n_dft_sites, len(f0.structure))
        self.assertEqual(f.base_dim, f0.base_dim + 1)
        self.assertEqual(f.tb_nelect, f0.tb_nelect)                  # no electrons from the extra site
        keys = f._get_param_keys()
        self.assertTrue(any(k.startswith("e_orbit") and k.endswith("_X_pz") for k in keys))
        self.assertTrue(any(k.startswith("v_") and "X_pz" in k for k in keys))
        # decoupled (all X integrals 0, X level far away): the atoms' bands are those of the model without X
        p0 = {k: (0.3 if k.startswith("v_") else 0.0) for k in f0._get_param_keys()}
        p = {k: (0.0 if "X_pz" in k and k.startswith("v_") else 50.0 if k.endswith("_X_pz") else p0.get(k, 0.0))
             for k in keys}
        k = np.asarray(f.kpoints)[:6]
        e0 = np.array([np.linalg.eigvalsh(f0.build_hamiltonian(q, p0)) for q in k])
        e = np.array([np.linalg.eigvalsh(f.build_hamiltonian(q, p)) for q in k])
        self.assertTrue(np.allclose(e[:, :e0.shape[1]], e0, atol=1e-9))
        self.assertTrue(np.allclose(e[:, e0.shape[1]:], 50.0, atol=1e-9))
        f._prepare_fast_model()
        fast = np.linalg.eigvalsh(f._fast_H_S({**p, **{kk: 0.1 for kk in keys if "X_pz" in kk and kk.startswith("v_")}},
                                              f._fast["phase_full"][:6])[0])
        p2 = {**p, **{kk: 0.1 for kk in keys if "X_pz" in kk and kk.startswith("v_")}}
        ref = np.array([np.linalg.eigvalsh(f.build_hamiltonian(q, p2)) for q in k])
        self.assertTrue(np.allclose(fast, ref, atol=1e-8))

    def test_label_must_not_be_an_element(self):
        with self.assertRaises(ValueError):
            self.sk.normalise_extra_sites({"O": [[0, 0, 0]]})
        self.assertEqual(self.sk.normalise_extra_sites({"X": [[0.5, 0, 0], [0, 0.5, 0]]}),
                         [("X", [0.5, 0.0, 0.0]), ("X", [0.0, 0.5, 0.0])])


if __name__ == "__main__":
    unittest.main()
