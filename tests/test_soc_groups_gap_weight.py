# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Spin-orbit lambda per symmetry subshell block (soc_orbitals may name d_t2g, d_eg, pxy, pz, ... next to families)
and gap-weighted residuals (fit(gap_weight=...)).

Bcc Fe (tests/data/examples/iron-soc-qe, spin-orbit, cubic axes along x, y, z):
* ['d'] keeps one lambda for the whole d shell also when d is split into t2g / e_g; ['d_t2g', 'd_eg'] gives
  lambda inside t2g and between t2g and e_g (L vanishes inside e_g, so no parameter there); p splits the same way;
* equal block lambdas reproduce the family lambda exactly; a cross-block lambda only couples t2g and e_g;
* a split model starts from a family-lambda fit (split_start);
* gap residuals: zero for a common shift of the bands, absent when gap_weight = 0, weights as documented.
"""
import unittest

import _paths
import numpy as np

HAS = _paths.HAS_SCIENCE

if HAS:
    from test_skfitter_exchange_symmetry import FE_DIR, fitter, params
else:  # pragma: no cover
    FE_DIR = ""


class SocKeyResolution(unittest.TestCase):
    def test_soc_key(self):
        from skfitter.core import soc_key as k
        self.assertEqual(k("Ir", "d_t2g", "d_eg", None), "lambda_Ir_d")
        self.assertEqual(k("Ir", "d_t2g", "d_t2g", {"Ir": ["d"]}), "lambda_Ir_d")
        self.assertEqual(k("Ir", "d_t2g", "d_t2g", {"Ir": ["d_t2g", "d_eg"]}), "lambda_Ir_d_t2g")
        self.assertEqual(k("Ir", "d_t2g", "d_eg", {"Ir": ["d_t2g", "d_eg"]}), "lambda_Ir_d_eg_d_t2g")
        self.assertEqual(k("Ir", "d_eg", "d_t2g", {"Ir": ["d_t2g", "d_eg"]}), "lambda_Ir_d_eg_d_t2g")
        self.assertEqual(k("Ir", "d_t2g", "d_t2g", {"Ir": ["d", "d_eg"]}), "lambda_Ir_d")   # family covers the rest
        self.assertEqual(k("Ir", "d_t2g", "d_eg", {"Ir": ["d", "d_eg"]}), "lambda_Ir_d_eg_d_t2g")
        self.assertIsNone(k("Ir", "d_t2g", "d_t2g", {"Ir": ["p"]}))
        self.assertIsNone(k("Ir", "pz", "d_t2g", None))                                    # different l
        self.assertIsNone(k("Ir", "s", "s", None))
        self.assertEqual(k("Mn", "pxy", "pz", {"Mn": ["pxy", "pz"]}), "lambda_Mn_pxy_pz")


@unittest.skipUnless(HAS and FE_DIR, "needs scipy, pymatgen and the iron-soc-qe example")
class SocGroups(unittest.TestCase):
    SPLIT = ["s", "p", "d_t2g", "d_eg"]

    def lambdas(self, f):
        return sorted(k for k in f._get_param_keys() if k.startswith("lambda_"))

    def test_keys(self):
        self.assertEqual(self.lambdas(fitter(self.SPLIT, ["d"])), ["lambda_Fe_d", "lambda_Fe_p"])
        self.assertEqual(self.lambdas(fitter(self.SPLIT, ["d"], soc_orbitals={"Fe": ["p", "d_t2g", "d_eg"]})),
                         ["lambda_Fe_d_eg_d_t2g", "lambda_Fe_d_t2g", "lambda_Fe_p"])

    def test_l_vanishes_inside_pz_and_eg(self):
        """The blocks that get no parameter: L has no matrix elements inside pz or inside e_g."""
        from skfitter.core import SKFitter, sub_basis
        for fam, sub, other in (("p", "pz", "pxy"), ("d", "d_eg", "d_t2g")):
            Ls = SKFitter._get_angular_momentum_matrices(fam)
            self.assertLess(max(np.abs(sub_basis(sub) @ L @ sub_basis(sub).T).max() for L in Ls), 1e-12)
            self.assertGreater(max(np.abs(sub_basis(sub) @ L @ sub_basis(other).T).max() for L in Ls), 0.1)
            self.assertGreater(max(np.abs(sub_basis(other) @ L @ sub_basis(other).T).max() for L in Ls), 0.1)

    def test_equal_lambdas_reproduce_family(self):
        fam = fitter(self.SPLIT, ["d"], soc_orbitals={"Fe": ["p", "d"]})
        spl = fitter(self.SPLIT, ["d"], soc_orbitals={"Fe": ["p", "d_t2g", "d_eg"]})
        p = params(fam, lambda_Fe_d=0.07, lambda_Fe_p=0.2)
        q = {k: v for k, v in p.items() if k != "lambda_Fe_d"}
        q.update(lambda_Fe_d_t2g=0.07, lambda_Fe_d_eg_d_t2g=0.07)
        for k in (np.array([0.0, 0.0, 0.0]), np.array([0.31, -0.17, 0.42])):
            self.assertTrue(np.allclose(fam.build_hamiltonian(k, p), spl.build_hamiltonian(k, q), atol=1e-12))
        spl.opt_params = q
        fam.opt_params = p
        self.assertTrue(np.allclose(np.linalg.eigvalsh(spl._tb_orthogonal_hamiltonians(spl.kpoints[:5])),
                                    np.linalg.eigvalsh(fam._tb_orthogonal_hamiltonians(fam.kpoints[:5])), atol=1e-10))

    def test_cross_block_only_couples_t2g_and_eg(self):
        f = fitter(self.SPLIT, ["d"], soc_orbitals={"Fe": ["p", "d_t2g", "d_eg"]})
        p = params(f, lambda_Fe_d_t2g=0.0, lambda_Fe_d_eg_d_t2g=0.0)
        k = np.array([0.2, 0.1, -0.3])
        dH = f.build_hamiltonian(k, dict(p, lambda_Fe_d_eg_d_t2g=0.1)) - f.build_hamiltonian(k, p)
        N = f.base_dim
        lab = []                                          # subshell of every spin-less orbital
        for site, subs in enumerate(f.site_orbitals):
            for sub in subs:
                lab += [(site, sub)] * f.SUB_ORBITALS[sub]["dim"]
        lab = lab + lab                                   # spin up, spin down
        rows, cols = np.nonzero(np.abs(dH) > 1e-12)
        self.assertGreater(len(rows), 0)
        for r, c in zip(rows, cols):
            self.assertEqual(lab[r][0], lab[c][0])                       # on-site
            self.assertEqual({lab[r][1], lab[c][1]}, {"d_t2g", "d_eg"})   # only between t2g and e_g
        self.assertEqual(dH.shape, (2 * N, 2 * N))

    def test_split_start_from_family(self):
        spl = fitter(self.SPLIT, ["d"], soc_orbitals={"Fe": ["p", "d_t2g", "d_eg"]})
        out = spl.split_start({"lambda_Fe_d": 0.06, "lambda_Fe_p": 0.2})
        self.assertEqual(out["lambda_Fe_d_t2g"], 0.06)
        self.assertEqual(out["lambda_Fe_d_eg_d_t2g"], 0.06)
        self.assertNotIn("lambda_Fe_p", out)                              # already present

    def test_sk_model_keeps_soc_orbitals(self):
        """SKModel (Properties, Wannier90 export, wcc) must use the fit's soc_orbitals: with subshell lambdas, or a
        family left out, the default (every p/d family with lambda_<El>_<family>) gives a different H."""
        import json
        from skfitter.model.sk import SKModel
        for soc in ({"Fe": ["p", "d_t2g", "d_eg"]}, {"Fe": ["d"]}):
            f = fitter(self.SPLIT, ["d"], soc_orbitals=soc)
            p = params(f, 5, lambda_Fe_p=0.3, lambda_Fe_d=0.08, lambda_Fe_d_t2g=0.05, lambda_Fe_d_eg_d_t2g=0.12)
            m = SKModel.from_dict(json.loads(json.dumps(SKModel.from_fitter(f, p).to_dict())))
            self.assertEqual(m.soc_orbitals, soc)
            kk = np.asarray(f.kpoints[:4])
            Em = np.array([np.linalg.eigvalsh(m.bloch(k)) for k in kk])
            Ef = np.array([np.linalg.eigvalsh(f.build_hamiltonian(k, p)) for k in kk])
            self.assertLess(np.abs(Em - Ef).max(), 1e-9)

    def test_bad_subshell(self):
        with self.assertRaises(ValueError) as cm:
            fitter(["s", "p", "d"], ["d"], soc_orbitals={"Fe": ["d_t2g"]})
        self.assertIn("not one of its orbital groups", str(cm.exception))


@unittest.skipUnless(HAS and FE_DIR, "needs scipy, pymatgen and the iron-soc-qe example")
class GapWeights(unittest.TestCase):
    def setUp(self):
        self.f = fitter(["s", "p", "d"], ["d"])
        self.f.opt_params = params(self.f)

    def test_weights(self):
        f = self.f
        dft = np.asarray(f.target_dft_bands, dtype=float)
        G = f._build_gap_weights(4.0, gap_scale=0.05, gap_min=0.005, gap_max=0.5, gap_window=0.5)
        self.assertEqual(G.shape, (dft.shape[0], dft.shape[1] - 1))
        dD = np.diff(dft, axis=1)
        mid = 0.5 * (dft[:, 1:] + dft[:, :-1])
        ok = (dD >= 0.005) & (dD <= 0.5)
        self.assertTrue(np.all(G[~ok] == 0.0))
        expect = 2.0 * np.exp(-(mid / 0.5) ** 2) * 0.05 / (dD + 0.05)
        self.assertTrue(np.allclose(G[ok], expect[ok]))
        self.assertLessEqual(G.max(), 2.0)
        with self.assertRaises(ValueError):
            f._build_gap_weights(1.0, gap_min=0.5, gap_max=0.1)

    def test_residuals(self):
        f = self.f
        x = np.array([f.opt_params[k] for k in f._get_param_keys()])
        f._gap_w = None
        r0 = f._residuals(x)
        nk, nb = len(f.kpoints), len(f.target_tb_band_indices)
        self.assertEqual(len(r0), nk * nb)
        f._gap_w = f._build_gap_weights(10.0)
        r1 = f._residuals(x)
        self.assertEqual(len(r1), nk * nb + nk * (nb - 1))
        self.assertTrue(np.allclose(r1[:nk * nb], r0))
        E, dft = f._selected_bands(f.opt_params)
        self.assertGreater(np.abs(f._gap_residuals(E, dft)).sum(), 0.0)
        dft = np.asarray(dft, dtype=float)
        self.assertTrue(np.allclose(f._gap_residuals(dft + 0.3, dft), 0.0))      # a common shift costs nothing
        f._gap_w = None

    def test_report_and_short_fit(self):
        f = self.f
        rep = f.gap_error_report()
        self.assertEqual(set(rep), {"rms_meV", "median_relative", "n_pairs"})
        self.assertGreater(rep["n_pairs"], 0)
        start = dict(f.opt_params)
        f.fit(method="ls", n_starts=1, refine=False, refine_max_nfev=2, initial_params=start, seed=0,
              gap_weight=5.0)
        self.assertTrue(np.isfinite(f.gap_error_report()["rms_meV"]))


if __name__ == "__main__":
    unittest.main()
