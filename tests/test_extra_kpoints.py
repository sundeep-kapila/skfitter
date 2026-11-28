# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Band data off the k-path ([dft.extra] / SKFitter.set_extra_kpoints): a second data set fitted with the path, with
a held-out part that is only reported. Bcc Fe (iron-soc-qe): path k-points re-used as 'extra' points must give the
same errors as on the path."""
import unittest

import _paths
import numpy as np

HAS = _paths.HAS_SCIENCE

if HAS:
    from test_skfitter_exchange_symmetry import FE_DIR, fitter, params
else:  # pragma: no cover
    FE_DIR = ""


@unittest.skipUnless(HAS and FE_DIR, "needs scipy, pymatgen and the iron-soc-qe example")
class ExtraKpoints(unittest.TestCase):
    def setUp(self):
        self.f = fitter(["s", "p", "d"], ["d"])
        self.f.opt_params = params(self.f)
        self.idx = np.arange(0, len(self.f.kpoints), 3)

    def add(self, **kw):
        f = self.f
        return f.set_extra_kpoints(np.asarray(f.kpoints)[self.idx], np.asarray(f._all_dft_energies)[self.idx], **kw)

    def test_split_and_errors(self):
        f = self.f
        ex = self.add(holdout=0.25, seed=3)
        n = len(self.idx)
        self.assertEqual(len(ex["k_test"]), int(round(0.25 * n)))
        self.assertEqual(len(ex["k_fit"]) + len(ex["k_test"]), n)
        ex = self.add()                                              # all fitted
        E, D = f._selected_bands(f.opt_params)
        Ex = f._extra_bands(f.opt_params, "fit")
        self.assertTrue(np.allclose(Ex, np.asarray(E)[self.idx], atol=1e-9))
        self.assertTrue(np.allclose(ex["dft_fit"], np.asarray(D)[self.idx]))
        rep = f.extra_error_report()
        path = 1000 * np.sqrt(np.mean((np.asarray(E)[self.idx] - np.asarray(D)[self.idx]) ** 2))
        self.assertAlmostEqual(rep["fit"]["rmse_meV"], path, places=6)
        self.assertNotIn("holdout", rep)

    def test_residuals(self):
        f = self.f
        x = np.array([f.opt_params[k] for k in f._get_param_keys()])
        f._gap_w = None
        r0 = f._residuals(x)
        self.add(weight=4.0, holdout=0.5)
        r1 = f._residuals(x)
        nfit, nb = f.extra["dft_fit"].shape
        self.assertEqual(len(r1), len(r0) + nfit * nb)
        E = f._extra_bands(f.opt_params, "fit")
        self.assertTrue(np.allclose(r1[len(r0):], (2.0 * (E - f.extra["dft_fit"])).ravel()))   # sqrt(weight) = 2
        f._extra_gap_w = f._build_gap_weights(10.0, dft=f.extra["dft_fit"])
        self.assertEqual(len(f._residuals(x)), len(r0) + nfit * nb + nfit * (nb - 1))
        self.assertEqual(f._extra_n_residuals(), nfit * nb + nfit * (nb - 1))

    def test_short_fit(self):
        f = self.f
        self.add(holdout=0.3)
        f.fit(method="ls", n_starts=1, refine=False, refine_max_nfev=2, initial_params=dict(f.opt_params), seed=0,
              add_weight_at_fermi_bands=True, gap_weight=5.0)
        rep = f.extra_error_report()
        self.assertEqual(set(rep), {"fit", "holdout"})
        self.assertTrue(np.isfinite(rep["holdout"]["rmse_meV"]))

    def test_errors(self):
        f = self.f
        k = np.asarray(f.kpoints)[:3]
        with self.assertRaises(ValueError):
            f.set_extra_kpoints(k, np.asarray(f._all_dft_energies)[:3, :2])        # too few bands
        with self.assertRaises(ValueError):
            f.set_extra_kpoints(k, np.asarray(f._all_dft_energies)[:3], holdout=1.0)
        with self.assertRaises(ValueError):
            f.set_extra_kpoints(k, np.asarray(f._all_dft_energies)[:2])            # shapes differ


if __name__ == "__main__":
    unittest.main()
