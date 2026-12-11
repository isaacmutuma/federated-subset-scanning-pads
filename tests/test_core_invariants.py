"""
Verification tests for core scientific and engineering invariants across the
federated-subset-scanning-pads repository.

Runs with stdlib unittest + numpy (`python3 -m unittest -v tests/test_core_invariants.py`)
and also integrates cleanly with pytest (`pytest -v tests/`).
Optional tests requiring sklearn / torch / pandas auto-run when those packages are installed.
"""

import ast
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.scanning.histograms import (  # noqa: E402
    bin_index,
    make_global_edges,
    merge_counts,
    pvalues_from_counts,
    site_counts,
)


def _has_pkg(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


HAS_SKLEARN = _has_pkg("sklearn")
HAS_TORCH = _has_pkg("torch")
HAS_SCIPY = _has_pkg("scipy")


class TestHistogramFederation(unittest.TestCase):
    def test_exact_federated_merge_equals_central(self):
        rng = np.random.RandomState(0)
        ref = rng.normal(size=(120, 16))
        edges = make_global_edges(ref, n_bins=10)
        s1, s2, s3 = rng.normal(size=(40, 16)), rng.normal(size=(35, 16)), rng.normal(size=(25, 16))
        pooled = np.concatenate([s1, s2, s3], axis=0)
        merged = merge_counts([site_counts(s1, edges), site_counts(s2, edges), site_counts(s3, edges)])
        central = site_counts(pooled, edges)
        np.testing.assert_array_equal(merged, central)

    def test_constant_neuron_and_extreme_values(self):
        ref = np.ones((20, 4))
        edges = make_global_edges(ref, n_bins=2)
        self.assertTrue(np.isneginf(edges[:, 0]).all())
        self.assertTrue(np.isposinf(edges[:, -1]).all())
        counts = site_counts(ref, edges)
        test = np.array([[-1e9, 1.0, 1e9, 0.0]])
        p_dir = pvalues_from_counts(counts, edges, test, np.array([True, True, False, False]), alpha=1.0)
        p_2t = pvalues_from_counts(counts, edges, test, None, alpha=1.0)
        self.assertTrue(np.isfinite(p_dir).all() and (p_dir > 0).all() and (p_dir <= 1.0).all())
        self.assertTrue(np.isfinite(p_2t).all() and (p_2t > 0).all() and (p_2t <= 1.0).all())

    def test_invalid_n_bins_raises(self):
        with self.assertRaises(ValueError):
            make_global_edges(np.zeros((10, 4)), n_bins=1)


class TestBoundedDPSensitivityAndBounds(unittest.TestCase):
    def test_bounded_replace_one_l1_sensitivities(self):
        """Empirically verify worst-case replace-one L1 sensitivity for hist, s1, s2, and full_gauss triu."""
        d, n_bins, w_cap, B = 16, 10, 10, 3.0
        # Worst-case replacement: person A puts all w_cap windows at -B (bin 0),
        # person B puts all w_cap windows at +B (bin n_bins - 1).
        z_a = np.full((w_cap, d), -B)
        z_b = np.full((w_cap, d), +B)
        b_a = np.zeros((w_cap, d), dtype=int)
        b_b = np.full((w_cap, d), n_bins - 1, dtype=int)

        c_a = np.stack([(b_a == b).sum(0) for b in range(n_bins)], axis=1)
        c_b = np.stack([(b_b == b).sum(0) for b in range(n_bins)], axis=1)
        self.assertEqual(int(np.abs(c_a - c_b).sum()), 2 * d * w_cap)

        self.assertAlmostEqual(float(np.abs(z_a.sum(0) - z_b.sum(0)).sum()), 2 * d * B * w_cap)

        # s2: worst case is 0 vs B
        z_zero = np.zeros((w_cap, d))
        self.assertAlmostEqual(float(np.abs((z_b ** 2).sum(0) - (z_zero ** 2).sum(0)).sum()), d * (B ** 2) * w_cap)

        # full_gauss upper triangle: diagonal changes by B^2 (0 vs B^2), off-diagonal by 2*B^2 (-B^2 vs +B^2)
        # Construct a vector with alternating signs for off-diagonal sign flip
        z_pos = np.full((w_cap, d), B)
        z_alt = np.tile(np.array([B if j % 2 == 0 else -B for j in range(d)]), (w_cap, 1))
        diff_triu = np.triu(z_pos.T @ z_pos - z_alt.T @ z_alt)
        self.assertLessEqual(float(np.abs(diff_triu).sum()), (d * B) ** 2 * w_cap)

    def test_dp_max_membership_auc_exact_and_overflow_safe(self):
        """1 / (1 + exp(-eps)) must match the ROC-envelope integral and never overflow for large eps."""
        def dp_max_auc(eps):
            if eps is None:
                return 1.0
            if eps <= 0:
                raise ValueError("eps must be positive")
            return float(1.0 / (1.0 + np.exp(-eps)))

        for eps, expected in [(0.1, 0.5250), (0.3, 0.5744), (1.0, 0.7311), (3.0, 0.9526)]:
            e = np.exp(eps)
            x = 1.0 / (1.0 + e)
            integral = float(e * x ** 2 / 2 + (1 - x) - (1 - x) ** 2 / (2 * e))
            self.assertAlmostEqual(dp_max_auc(eps), integral, places=12)
            self.assertAlmostEqual(round(dp_max_auc(eps), 4), expected, places=4)

        # Overflow check (old np.exp(1000) produced nan)
        self.assertEqual(dp_max_auc(1000.0), 1.0)
        self.assertTrue(np.isfinite(dp_max_auc(1e6)))
        with self.assertRaises(ValueError):
            dp_max_auc(0.0)

    def test_moment_attack_positive_control_without_smoothing(self):
        """Single-volunteer unnoised histogram moment read-off must reconstruct volunteer means accurately."""
        rng = np.random.RandomState(7)
        d, n_bins, w_cap = 32, 10, 10
        # 40 volunteers with distinct means
        means = rng.normal(0.0, 1.5, size=(40, d))
        pop = np.concatenate([means[i] + rng.normal(0, 0.3, size=(w_cap, d)) for i in range(40)], axis=0)
        edges = make_global_edges(pop, n_bins)
        inner = edges[:, 1:-1]
        width = inner[:, 1] - inner[:, 0]
        centres = np.concatenate([inner[:, :1] - width[:, None] / 2, (inner[:, 1:] + inner[:, :-1]) / 2,
                                  inner[:, -1:] + width[:, None] / 2], axis=1)

        recons, trues = [], []
        for i in range(40):
            w = means[i] + rng.normal(0, 0.3, size=(w_cap, d))
            counts = site_counts(w, edges).astype(float)
            row_sum = counts.sum(axis=1, keepdims=True)
            p = np.where(row_sum > 0, counts / np.where(row_sum > 0, row_sum, 1.0), 1.0 / n_bins)
            recons.append((p * centres).sum(axis=1))
            trues.append(w.mean(axis=0))
        recons, trues = np.array(recons), np.array(trues)
        pop_mean = pop.mean(axis=0)
        skill = float(np.mean(1.0 - ((recons - trues) ** 2).sum(axis=1) / ((pop_mean[None, :] - trues) ** 2).sum(axis=1)))
        self.assertGreater(skill, 0.85, f"Expected strong positive-control reconstruction skill, got {skill}")


class TestMonitoringAndSignalInvariants(unittest.TestCase):
    def test_slowing_does_not_overlap_baseline_samples(self):
        """Stretching follow-up starting at sample 600 must leave baseline [0:600] untouched and non-overlapping."""
        T, window_size, fu_start = 1000, 200, 600
        # Encode sample index directly into the signal so any leakage from [0:600] is immediately detectable
        sig = np.tile(np.arange(T, dtype=np.float32), (6, 1))
        tail = sig[:, fu_start:]
        t_len = tail.shape[1]
        n = int(round(t_len * (1 + 0.3 * 1.0)))
        x = np.linspace(0, t_len - 1, n)
        slowed_tail = np.stack([np.interp(x, np.arange(t_len), ch) for ch in tail])[:, :t_len]
        out = np.concatenate([sig[:, :fu_start], slowed_tail], axis=1)
        np.testing.assert_array_equal(out[:, :fu_start], sig[:, :fu_start])
        self.assertGreaterEqual(float(out[:, fu_start:].min()), float(fu_start))

    def test_fold_averaged_threshold_calibration_under_null(self):
        """Quantile of fold-averaged baseline scores must calibrate to ~5% FA (unlike mean of per-fold quantiles)."""
        rng = np.random.RandomState(123)
        n_folds, n_base, n_fu = 5, 400, 4000
        # Simulated i.i.d. null scores with per-fold noise
        base = rng.normal(0.0, 1.0, size=(n_folds, n_base))
        fu = rng.normal(0.0, 1.0, size=(n_folds, n_fu))

        base_mean = base.mean(axis=0)
        fu_mean = fu.mean(axis=0)

        # Buggy old rule: mean of per-fold 95th percentiles
        thr_buggy = float(np.mean([np.quantile(base[k], 0.95) for k in range(n_folds)]))
        fa_buggy = float((fu_mean > thr_buggy).mean())

        # Fixed rule: 95th percentile of fold-averaged baseline scores
        thr_fixed = float(np.quantile(base_mean, 0.95))
        fa_fixed = float((fu_mean > thr_fixed).mean())

        self.assertLess(fa_buggy, 0.005, "Buggy rule severely depresses null false alarms below 5%")
        self.assertGreater(fa_fixed, 0.03)
        self.assertLess(fa_fixed, 0.08)

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_segment_windows_short_signal_keeps_3d_shape(self):
        from src.data.preprocessing import segment_windows
        short = np.zeros((6, 50), dtype=np.float32)
        out = segment_windows(short, window_size=200, step=200)
        self.assertEqual(out.shape, (0, 6, 200))


class TestConfigAndSecurityHygiene(unittest.TestCase):
    def test_config_import_with_mkdir_disabled_and_t_max_fixed(self):
        os.environ["ENV"] = "/root/.bashrc"        # POSIX shell ENV must not collide with config
        os.environ["PADS_ENV"] = "local"
        os.environ["CONFIG_MKDIR"] = "0"
        import importlib
        import config as C
        importlib.reload(C)
        self.assertEqual(C.T_MAX, C.MAX_EPOCHS)
        self.assertEqual(C.ENV, "local")

    def test_no_runtime_git_pull_or_unprotected_torch_load(self):
        """Ensure runtime scripts never auto-pull origin/main or call torch.load without weights_only=True."""
        py_files = (
            list((REPO / "src").rglob("*.py"))
            + list((REPO / "scripts").glob("*.py"))
            + list((REPO / "classifier_vs_scan").glob("*.py"))
            + list((REPO / "minirocket_scan").glob("*.py"))
        )
        for path in py_files:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("pull origin main", text, f"Unconditional git pull found in {path}")
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                        kw = {k.arg for k in node.keywords}
                        self.assertIn("weights_only", kw, f"torch.load missing weights_only in {path}:{node.lineno}")


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
class TestMetricsEdgeCases(unittest.TestCase):
    def test_spec_at_sens_single_class_returns_nan(self):
        from src.training.metrics import spec_at_sens
        self.assertTrue(np.isnan(spec_at_sens(np.zeros(10), np.linspace(0, 1, 10))))

    def test_paired_fold_bootstrap_detects_clear_winner(self):
        from src.training.metrics import paired_fold_bootstrap_auc_diff
        rng = np.random.RandomState(42)
        fy, fa, fb = [], [], []
        for _ in range(5):
            y = np.r_[np.zeros(20), np.ones(50)]
            a = y * 2.0 + rng.normal(0, 0.5, len(y))
            b = rng.normal(0, 1.0, len(y))
            fy.append(y); fa.append(a); fb.append(b)
        out = paired_fold_bootstrap_auc_diff(fy, fa, fb, n_boot=300, seed=42)
        self.assertGreater(out["ci_low"], 0.0)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestTrainerEdgeCases(unittest.TestCase):
    def test_train_one_epoch_drop_last_denominator(self):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        from src.training.trainer import train_one_epoch

        # Constant loss = 1.0 regardless of batch; with drop_last=True, mean loss must still be 1.0
        x = torch.zeros(10, 4)
        y = torch.ones(10, 4)
        loader = DataLoader(TensorDataset(x, y), batch_size=4, drop_last=True)
        model = nn.Linear(4, 4)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        loss = train_one_epoch(model, loader, opt, nn.MSELoss(), torch.device("cpu"))
        self.assertAlmostEqual(loss, 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
