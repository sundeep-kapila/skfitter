"""SKFitter's AHC and SHC against WannierBerri (optional; skipped when WannierBerri 26+ is not installed): the
bridge (skfitter/external/wb_bridge.py, run in its own process) must reproduce SKFitter's Fermi-sea sums on the same
k-mesh at T = 0. Bcc Fe (iron-soc-qe), orthogonal, spin-orbit, magnetic along z."""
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
