# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""SKFitter's AHC and SHC against WannierBerri (optional; skipped when WannierBerri 26+ is not installed): the
bridge (skfitter/external/wb_bridge.py, run in its own process) must reproduce SKFitter's Fermi-sea sums on the same
k-mesh at T = 0. Bcc Fe (iron-soc-qe), orthogonal, spin-orbit, magnetic along z."""
import json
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


def _wb_ok():
    if not HAS:
        return False
    from skfitter import wannier as W
    return W.wannierberri_status()["ok"]


@unittest.skipUnless(HAS and FE_DIR and _wb_ok(), "needs scipy, pymatgen, the iron example and WannierBerri 26+")
class WannierBerriCheck(unittest.TestCase):
    def test_ahc_shc_agree(self):
        from skfitter import wannier as W
        f = fitter(["s", "p", "d"], ["d"])
        f.opt_params = params(f, lambda_Fe_d=0.06, lambda_Fe_p=0.1, delta_spin_Fe_d=2.0)
        d = tempfile.mkdtemp(prefix="skwb_")
        info = W.export(f, d, "fe", formats=("npz",), log=lambda *a: None)
        ef = np.array([-0.2, 0.0, 0.2])
        spin = np.stack(info["kernel"].spin_operators(), axis=-1)
        wb = W.run_wannierberri(info["files"]["npz"], d, [6, 6, 6], ef, spin=spin)
        self.assertEqual(wb["mesh"], [6, 6, 6])
        _, _, o = f.compute_anomalous_hall_conductivity(nk=(6, 6, 6), component="z", efermi_range=(-0.2, 0.2),
                                                        num_efermi=3, smearing=0.0, refine=False, show=False)
        A = np.asarray(wb["ahc"]["sigma"])
        self.assertTrue(np.allclose(A[:, 2], o["sigma"], atol=1e-3 * (1 + np.abs(o["sigma"]).max())))
        _, _, o = f.compute_spin_hall_conductivity(nk=(6, 6, 6), spin="z", alpha="x", beta="y",
                                                   efermi_range=(-0.2, 0.2), num_efermi=3, smearing=0.0,
                                                   refine=False, show=False)
        S = np.asarray(wb["shc"]["sigma"])[:, 0, 1, 2]                      # (E, alpha, beta, spin)
        self.assertTrue(np.allclose(S, o["sigma"], atol=1e-3 * (1 + np.abs(o["sigma"]).max())))
        self.assertTrue(os.path.isfile(os.path.join(d, "wb_log.txt")))


class UnevenFermiEnergies(unittest.TestCase):
    """S10: WannierBerri's static calculators at T = 0 take the Fermi energies as evenly spaced; wbcheck's list
    (a linspace with E_F = 0 added) is uneven unless 0 is a linspace point. Both codes run on the coarsest even grid
    holding every asked energy (PRAYOGA's rule) and the asked energies are reported."""

    def test_uniform_energies(self):
        from skfitter.wannier import uniform_energies
        even = np.linspace(-0.3, 0.3, 13)
        g, i = uniform_energies(even)
        self.assertIsNone(i)
        self.assertTrue(np.array_equal(g, even))
        E = np.union1d(np.linspace(-0.3, 0.3, 12), [0.0])
        g, i = uniform_energies(E)
        self.assertEqual(len(g), 23)
        self.assertTrue(np.allclose(np.diff(g), g[1] - g[0], atol=1e-12))
        self.assertTrue(np.allclose(g[i], E, atol=1e-12))
        g, i = uniform_energies(np.union1d(np.linspace(-2, 2, 200), [0.0]))
        self.assertEqual(len(g), 399)
        g, i = uniform_energies(np.union1d(np.linspace(-0.2, 0.5, 8), [0.0]))      # asymmetric range
        self.assertTrue(np.allclose(g[i], np.union1d(np.linspace(-0.2, 0.5, 8), [0.0]), atol=1e-12))
        with self.assertRaisesRegex(ValueError, "evenly spaced Fermi energies"):
            uniform_energies([0.0, 1.0, np.sqrt(2.0)])

    def test_bridge_gets_an_even_grid_and_results_come_back_at_the_asked_energies(self):
        """A stand-in bridge that returns sigma = E: the job holds an even grid, the result the asked energies."""
        from skfitter import wannier as W
        d = tempfile.mkdtemp(prefix="skwbu_")
        fake = os.path.join(d, "fake_bridge.py")
        with open(fake, "w", encoding="utf-8") as fh:
            fh.write("import json, sys\n"
                     "job = json.load(open(sys.argv[1]))\n"
                     "e = job['efermi']\n"
                     "json.dump({'version': 'fake', 'mesh': job['nk'], 'seconds': {'run': 0.0},\n"
                     "           'ahc': {'sigma': [[x, 2 * x, 3 * x] for x in e]}, 'shc': None},\n"
                     "          open(job['out'], 'w'))\n")
        old = W.BRIDGE
        W.BRIDGE = fake
        try:
            for E, n_grid in ((np.union1d(np.linspace(-0.3, 0.3, 12), [0.0]), 23), (np.linspace(-0.3, 0.3, 13), 13)):
                wb = W.run_wannierberri(os.path.join(d, "none.npz"), d, [2, 2, 2], E)
                with open(os.path.join(d, "wb_job.json"), encoding="utf-8") as fh:
                    grid = np.array(json.load(fh)["efermi"])
                self.assertTrue(np.allclose(np.diff(grid), grid[1] - grid[0], atol=1e-12))
                A = np.asarray(wb["ahc"]["sigma"])
                self.assertEqual(A.shape, (len(E), 3))
                self.assertTrue(np.allclose(A[:, 0], E, atol=1e-12) and np.allclose(A[:, 2], 3 * E, atol=1e-12))
                self.assertEqual(wb["efermi_grid"], n_grid)
                self.assertEqual(len(grid), n_grid)
            self.assertTrue(np.array_equal(grid, np.linspace(-0.3, 0.3, 13)))       # an even list goes as it is
        finally:
            W.BRIDGE = old

    @unittest.skipUnless(HAS and FE_DIR and _wb_ok(), "needs scipy, pymatgen, the iron example and WannierBerri 26+")
    def test_uneven_list_agrees_with_an_even_one(self):
        """WannierBerri on --ne 12 (+ E_F, uneven) = --ne 13 (even) at the common energies, and = SKFitter."""
        from skfitter import wannier as W
        f = fitter(["s", "p", "d"], ["d"])
        f.opt_params = params(f, lambda_Fe_d=0.06, lambda_Fe_p=0.1, delta_spin_Fe_d=2.0)
        d = tempfile.mkdtemp(prefix="skwbu_")
        info = W.export(f, d, "fe", formats=("npz",), log=lambda *a: None)
        e12 = np.union1d(np.linspace(-0.3, 0.3, 12), [0.0])
        e13 = np.linspace(-0.3, 0.3, 13)
        a12 = np.asarray(W.run_wannierberri(info["files"]["npz"], d, [6, 6, 6], e12)["ahc"]["sigma"])
        a13 = np.asarray(W.run_wannierberri(info["files"]["npz"], d, [6, 6, 6], e13)["ahc"]["sigma"])
        for e in (-0.3, 0.0, 0.3):
            i, j = int(np.argmin(np.abs(e12 - e))), int(np.argmin(np.abs(e13 - e)))
            self.assertTrue(np.allclose(a12[i], a13[j], atol=1e-6 * (1 + np.abs(a13).max())), (e, a12[i], a13[j]))
        g, idx = W.uniform_energies(e12)
        _, _, o = f.compute_anomalous_hall_conductivity(nk=(6, 6, 6), component="z", efermi_range=(g[0], g[-1]),
                                                        num_efermi=len(g), smearing=0.0, refine=False, show=False)
        sk = np.asarray(o["sigma"])[np.abs(np.asarray(o["efermi"])[None, :] - e12[:, None]).argmin(axis=1)]
        self.assertTrue(np.allclose(a12[:, 2], sk, atol=1e-3 * (1 + np.abs(sk).max())))


class BridgeIsSeparate(unittest.TestCase):
    def test_no_wannierberri_import(self):
        """SKFitter's own modules never import WannierBerri (GPL-2.0): only the separate bridge script does."""
        root = os.path.join(os.path.dirname(__file__), "..", "src", "skfitter")
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if fn.endswith(".py") and fn != "wb_bridge.py":
                    with open(os.path.join(dirpath, fn), encoding="utf-8") as fh:
                        text = fh.read()
                    self.assertNotIn("import wannierberri", text.replace("import wannierberri as wb; ", ""), fn)


if __name__ == "__main__":
    unittest.main()
