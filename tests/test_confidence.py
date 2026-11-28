# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""skfitter.confidence (the checks behind ``skfitter confidence``): metrics on synthetic data with known answers,
and a report on bcc Fe (iron-soc-qe, with projections) using path k-points as 'unseen' extra points."""
import os
import unittest

import _paths
import numpy as np

HAS = _paths.HAS_SCIENCE

if HAS:
    from test_skfitter_exchange_symmetry import FE_DIR, _qe_dir, fitter, params
else:  # pragma: no cover
    FE_DIR = ""


@unittest.skipUnless(HAS, "needs numpy, scipy")
class Helpers(unittest.TestCase):
    def test_grades(self):
        from skfitter import confidence as C
        self.assertEqual(C._grade(0.05, "M3_median_tvd"), "green")
        self.assertEqual(C._grade(0.15, "M3_median_tvd"), "amber")
        self.assertEqual(C._grade(0.5, "M3_median_tvd"), "red")
        self.assertEqual(C._grade(float("nan"), "M3_median_tvd"), "n/a")
        self.assertEqual(C._worst("green", "n/a", "amber"), "amber")
        self.assertEqual(C._worst("n/a"), "n/a")

    def test_window_band_edges_and_thresholds(self):
        from skfitter import confidence as C
        metal = np.array([[-0.3, -0.01, 0.02, 0.4]])
        self.assertEqual(C.energy_window(metal, 0.5)[:2], (-0.5, 0.5))
        ins = np.array([[-1.2, -0.56, 0.39, 1.0], [-1.16, -0.7, 0.49, 1.1]])          # MoS2-like: gap at E_F
        lo, hi, ref = C.energy_window(ins, 0.5)
        self.assertAlmostEqual(lo, -1.06) and self.assertAlmostEqual(hi, 0.89)
        self.assertIn("band edges", ref)
        self.assertTrue(C._in(np.array([-1.0, 0.8]), (lo, hi)).all())
        self.assertFalse(C._in(np.array([-1.2]), (lo, hi)).any())
        self.assertEqual(C._grade(0.23, "M3_p90_tvd"), "amber")                         # MoS2 path tail
        self.assertEqual(C._grade(0.18, "M3_p90_tvd"), "green")                         # Fe grid tail
        self.assertEqual(C.MIN_GAP_PAIRS, 10)
        self.assertTrue(C._in(np.array([-1.4, 1.1]), (-1.5, 1.2)).all())               # a requested range

    def test_jm_states_diagonalise_the_atomic_soc(self):
        """The |l j mj> built from SKFitter's L matrices: every eigenstate of L.S (SKFitter's spin-up/spin-down
        layout) lies in one j, with L.S = l/2 for j = l + 1/2 and -(l+1)/2 for j = l - 1/2."""
        from skfitter import confidence as C
        from skfitter.core import SKFitter
        S = [0.5 * np.array([[0, 1], [1, 0]]), 0.5 * np.array([[0, -1j], [1j, 0]]), 0.5 * np.diag([1.0, -1.0])]
        for fam, l in (("p", 1), ("d", 2), ("f", 3)):
            V, lab = C.jm_states(fam)
            self.assertEqual(sorted({x[0] for x in lab}), [l - 0.5, l + 0.5])
            L = SKFitter._get_angular_momentum_matrices(fam)
            w, X = np.linalg.eigh(sum(np.kron(Sa, np.asarray(La, complex)) for La, Sa in zip(L, S)))
            W = np.abs(V.conj().T @ X) ** 2
            up = np.array([x[0] == l + 0.5 for x in lab])
            for i in range(len(w)):
                in_up = W[up, i].sum()
                self.assertTrue(in_up > 1 - 1e-9 or in_up < 1e-9)
                self.assertAlmostEqual(w[i], l / 2 if in_up > 0.5 else -(l + 1) / 2, places=9)

    def test_gap_stats(self):
        from skfitter import confidence as C
        E = np.array([[-0.2, -0.17, 0.0, 0.1], [-0.3, -0.25, 0.05, 0.3]])
        st = C._gap_stats(E, E, 0.5)
        self.assertEqual(st["rms_meV"], 0.0)
        self.assertEqual(st["median_relative"], 0.0)
        self.assertAlmostEqual(st["small_gap_ratio_median"], 1.0)
        T = E.copy()
        T[:, 1] -= 0.01                                    # small gaps 10 meV narrower
        st = C._gap_stats(T, E, 0.5)
        self.assertGreater(st["rms_meV"], 5.0)
        self.assertLess(st["small_gap_ratio_median"], 1.0)
        self.assertAlmostEqual(C._gap_stats(E + 0.2, E, 0.5)["rms_meV"], 0.0)   # a common shift: no gap error
        # a doublet the model keeps degenerate (P·T) and an unsymmetrised DFT run splits by 6 meV is not a gap
        D = np.array([[-0.2, -0.194, 0.1]])
        T = np.array([[-0.2, -0.2, 0.1]])
        st = C._gap_stats(T, D, 0.5)
        self.assertEqual(st["n_doublets_left_out"], 1)
        self.assertEqual(st["n_pairs"], 1)

    def test_character(self):
        from skfitter import confidence as C
        chans = [("A", "s"), ("A", "p"), ("B", "d")]
        Cd = np.array([[[0.5, 0.3, 0.2]]])
        E = np.array([[0.1]])
        st = C._character_stats(Cd.copy(), Cd, E, chans, 0.5, np.array([[1.0]]))
        self.assertEqual(st["median_tvd"], 0.0)
        Ct = np.array([[[0.3, 0.3, 0.4]]])
        st = C._character_stats(Ct, Cd, E, chans, 0.5, np.array([[1.0]]))
        self.assertAlmostEqual(st["median_tvd"], 0.2)
        # a channel the DFT cannot project (A p) is left out and both sides renormalised
        Cd2 = np.array([[[0.5, 0.0, 0.5]]])
        Ct2 = np.array([[[0.4, 0.2, 0.4]]])
        st = C._character_stats(Ct2, Cd2, E, chans, 0.5, np.array([[1.0]]), np.array([True, False, True]))
        self.assertAlmostEqual(st["median_tvd"], 0.0)
        self.assertAlmostEqual(st["model_weight_unprojectable"], 0.2)
        st = C._character_stats(Ct, Cd, E, chans, 0.5, np.array([[0.2]]))           # mostly unprojected: left out
        self.assertEqual(st["n_states"], 0)


@unittest.skipUnless(HAS and FE_DIR, "needs scipy, pymatgen and the iron-soc-qe example")
class Report(unittest.TestCase):
    def test_fe_report(self):
        from skfitter import confidence as C
        from skfitter import workflow as J
        d = _qe_dir()
        dft = J.load_dft_espresso(os.path.join(d, "qe_bands.xml"), os.path.join(d, "qe_bands.in"),
                                  os.path.join(d, "qe_scf.out"), os.path.join(d, "qe_projwfc_up"), log=lambda *a: None)
        f = fitter(["s", "p", "d"], ["d"])
        f.opt_params = params(f, lambda_Fe_d=0.06, lambda_Fe_p=0.1, delta_spin_Fe_d=2.0)
        chans, rows = C.basis_channels(f)
        self.assertEqual(len(rows), f.total_dim)
        self.assertEqual(chans, [("Fe", "s"), ("Fe", "p"), ("Fe", "d")])
        E, Cm = C.model_states(f, np.asarray(f.kpoints)[:4], chans, rows)
        self.assertTrue(np.allclose(Cm.sum(axis=2), 1.0))                  # weights of each state sum to 1
        rep = C.report(f, dft, dft, extra_fitted=False, window=1.0)      # the path again as 'unseen' points
        m = rep["metrics"]
        self.assertAlmostEqual(m["M1"]["ratio"], 1.0, places=6)          # same points: same error
        self.assertAlmostEqual(m["M1"]["unseen_rmse_near_meV"], m["M1"]["path_rmse_near_meV"], places=6)
        self.assertIn(m["M3"]["grade"], ("green", "amber", "red"))
        self.assertIn("path", m["M3"])
        self.assertTrue(m["M7"]["orthogonal"])
        self.assertIn(rep["overall"], ("green", "amber", "red"))
        self.assertTrue(any(l.startswith("Overall") for l in C.summary_lines(rep)))
        rep2 = C.report(f, dft, dft, extra_fitted=True, test_index=[], window=1.0)
        self.assertEqual(rep2["metrics"]["M1"]["grade"], "n/a")
        r3 = C.report(f, dft, dft, extra_fitted=False, window=1.0, erange=(0.4, -0.6))   # a range replaces the window
        self.assertEqual(r3["energy_window_eV"], [-0.6, 0.4])
        self.assertEqual(r3["window_reference"], "requested range")
        self.assertLess(r3["metrics"]["M3"]["path"]["n_states"], m["M3"]["path"]["n_states"])
        # spin-orbit (j, mj) projections: M3 is graded per (l, j, |mj|), the shell-level numbers are reported
        if dft["meta"].get("jm_cols"):
            self.assertEqual(m["M3"]["graded_on"], "jmj")
            fp = m["M3"]["fine"]["path"]
            self.assertEqual(fp["n_states"], m["M3"]["path"]["n_states"])
            self.assertGreaterEqual(fp["median_tvd"] + 1e-12, m["M3"]["path"]["median_tvd"] - 0.02)


if __name__ == "__main__":
    unittest.main()
