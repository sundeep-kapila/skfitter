# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Indian Institute of Technology, Bombay
"""The DFT spin texture as a fit target (SKFitter.set_spin_targets, fit(spin_weight=...), spin_error_report) on bcc Fe
with spin-orbit coupling (iron-soc-qe): the model's <sigma> from the fast model equals the one from the properties
Kernel (orthogonal and non-orthogonal), residuals vanish for the model's own spin, degenerate states are left out,
and the spin data must fit the bands."""
import unittest

import _paths
import numpy as np

HAS = _paths.HAS_SCIENCE

if HAS:
    from test_skfitter_exchange_symmetry import FE_DIR, fitter, params
else:  # pragma: no cover
    FE_DIR = ""


def kernel_spins(f, p):
    """<sigma> of the target bands from the properties Kernel (Löwdin-orthogonalised H, sigma per site)."""
    from skfitter.wannier import kernel_of
    K = kernel_of(f, p)
    w, V = K.eig(np.asarray(f.kpoints, float))
    ops = K.spin_operators()
    s = np.stack([np.einsum("kai,ab,kbi->ki", V.conj(), o, V).real for o in ops], axis=-1)
    return w, s[:, f.target_tb_band_indices]


def as_texture(f, s_target, nb_all):
    """A spin-texture dict over all DFT bands holding s_target in the fitted window."""
    nk = s_target.shape[0]
    S = np.zeros((nk, nb_all, 3))
    S[:, f.target_indices] = s_target
    return {"sx": S[..., 0], "sy": S[..., 1], "sz": S[..., 2], "pairs": np.zeros((nk, nb_all), bool)}


@unittest.skipUnless(HAS and FE_DIR, "needs scipy, pymatgen and the iron-soc-qe example")
class SpinFit(unittest.TestCase):
    def check_against_kernel(self, f, p):
        fm = f._prepare_fast_model()
        w, s = f._model_spins(p, fm["phase_full"])
        wk, sk = kernel_spins(f, p)
        self.assertTrue(np.allclose(w, wk, atol=1e-8))
        ok = f._spin_degenerate_factor(w) > 0.999              # away from degeneracies the spin is gauge-free
        self.assertGreater(ok.mean(), 0.5)
        self.assertLess(np.abs(s - sk)[ok].max(), 1e-6)
        n = np.linalg.norm(s, axis=-1)
        self.assertLessEqual(n.max(), 1.0 + 1e-9)
        return s

    def test_matches_kernel_orthogonal(self):
        f = fitter(["s", "p", "d"], ["d"])
        self.check_against_kernel(f, params(f, lambda_Fe_d=0.06, delta_spin_Fe_d=2.0))

    def test_matches_kernel_non_orthogonal(self):
        f = fitter(["s", "p", "d"], ["d"], non_orthogonal=True)
        p = params(f, lambda_Fe_d=0.06, delta_spin_Fe_d=2.0)
        for k in p:
            if k.startswith("s_"):
                p[k] *= 0.1                                   # a well-conditioned overlap
        self.check_against_kernel(f, p)

    def test_residuals_report_and_checks(self):
        f = fitter(["s", "p", "d"], ["d"])
        p = params(f, lambda_Fe_d=0.06, delta_spin_Fe_d=2.0)
        f.opt_params = p
        fm = f._prepare_fast_model()
        _, s = f._model_spins(p, fm["phase_full"])
        nb_all = np.asarray(f._all_dft_energies).shape[1]
        f.set_spin_targets(as_texture(f, s, nb_all), "path")
        f._spin_w, f.spin_window = 0.1, 1e3                   # every state compared
        r = f._spin_residuals(p)
        self.assertEqual(len(r), 3 * s.shape[0] * s.shape[1])
        self.assertLess(np.abs(r).max(), 1e-9)                # the model's own spin: no residual
        rep = f.spin_error_report(p, window=1e3)["path"]
        self.assertLess(rep["median_dev"], 1e-9)
        self.assertEqual(rep["aligned"], 1.0)
        flipped = as_texture(f, -s, nb_all)
        f.set_spin_targets(flipped, "path")
        self.assertGreater(np.abs(f._spin_residuals(p)).max(), 0.05)
        self.assertLess(f.spin_error_report(p, window=1e3)["path"]["aligned"], 0.05)
        flipped["pairs"][:] = True                            # degenerate pairs are never compared
        f.set_spin_targets(flipped, "path")
        self.assertEqual(np.abs(f._spin_residuals(p)).max(), 0.0)
        with self.assertRaises(ValueError):
            f.set_spin_targets(as_texture(f, s[:-1], nb_all), "path")
        with self.assertRaises(ValueError):
            f.set_spin_targets(as_texture(f, s, nb_all), "extra")      # no extra k-points set
        g = fitter(["s", "p", "d"], ["d"])
        with self.assertRaisesRegex(ValueError, "spin texture"):
            g.fit(method="ls", n_starts=1, refine=False, initial_params=p, spin_weight=1.0)

    def test_short_fit_with_spin(self):
        f = fitter(["s", "p", "d"], ["d"])
        p = params(f, lambda_Fe_d=0.06, delta_spin_Fe_d=2.0)
        fm = f._prepare_fast_model()
        _, s = f._model_spins(p, fm["phase_full"])
        nb_all = np.asarray(f._all_dft_energies).shape[1]
        f.set_spin_targets(as_texture(f, s, nb_all), "path")
        f.fit(method="ls", n_starts=1, refine=True, refine_max_nfev=2, initial_params=p, seed=0, spin_weight=1.0,
              spin_window=2.0)
        self.assertTrue(np.isfinite(f.spin_error_report()["path"]["median_dev"]))


if __name__ == "__main__":
    unittest.main()
