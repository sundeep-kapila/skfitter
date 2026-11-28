# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""Wannier90 export (skfitter.wannier): an orthogonal model is written exactly (_hr.dat, _tb.dat, _hr.npz read back
give SKFitter's bands to 1e-9 eV), the files follow the Wannier90 layout, and the text files are skipped above the
size limit. Bcc Fe (iron-soc-qe), spin-orbit."""
import os
import tempfile
import unittest

import _paths
import numpy as np

HAS = _paths.HAS_SCIENCE

if HAS:
    from test_skfitter_exchange_symmetry import FE_DIR, fitter, params
else:  # pragma: no cover
    FE_DIR = ""


@unittest.skipUnless(HAS and FE_DIR, "needs scipy, pymatgen and the iron-soc-qe example")
class WannierExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from skfitter import wannier as W
        cls.W = W
        cls.f = fitter(["s", "p", "d"], ["d"])
        cls.f.opt_params = params(cls.f, lambda_Fe_d=0.06, lambda_Fe_p=0.1)
        cls.tmp = tempfile.mkdtemp(prefix="skw_")
        cls.info = W.export(cls.f, cls.tmp, "fe", log=lambda *a: None)

    def test_exact_and_round_trip(self):
        W, f, info = self.W, self.f, self.info
        self.assertIsNone(info["mesh"])
        for src in (info["files"]["npz"], info["files"]["hr"]):        # read back from the files
            rep = W.compare_bands(f, src)
            for s in rep["sets"].values():
                self.assertLess(s["max_meV"], 1e-6)
        a, D = W.read_hr(info["files"]["hr"])
        self.assertEqual(D, info["D"])
        self.assertEqual(set(a), set(info["blocks"]))
        for R, h in info["blocks"].items():
            self.assertTrue(np.allclose(a[R], h, atol=1e-9))

    def test_tb_layout(self):
        info = self.info
        with open(info["files"]["tb"], encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        self.assertTrue(np.allclose([[float(x) for x in l.split()] for l in lines[1:4]],
                                    self.f.structure.lattice.matrix))
        self.assertEqual(int(lines[4]), info["D"])
        self.assertEqual(int(lines[5]), info["n_R"])
        with open(info["files"]["centres"], encoding="utf-8") as fh:
            c = fh.read().splitlines()
        self.assertEqual(int(c[0]), info["D"] + len(self.f.structure))
        self.assertEqual(sum(1 for l in c[2:] if l.startswith("X ")), info["D"])

    def test_size_limit(self):
        d = tempfile.mkdtemp(prefix="skw2_")
        info = self.W.export(self.f, d, "fe", max_text_mb=1e-6, log=lambda *a: None)
        self.assertIn("npz", info["files"])
        self.assertEqual(set(info["skipped"]), {"hr", "tb"})
        self.assertFalse(os.path.exists(os.path.join(d, "fe_hr.dat")))


if __name__ == "__main__":
    unittest.main()
