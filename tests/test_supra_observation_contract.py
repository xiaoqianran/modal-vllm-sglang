"""Deterministic CPU evidence for opt-in SUPRA correspondence prototype."""
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import scipy  # optional CPU oracle dependencies
except ImportError as exc:
    raise unittest.SkipTest('NumPy/SciPy CPU oracle dependencies missing') from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "3d-001-wangp-pixal3d"))
from supra_observation_contract import (
    ObservationNotTrusted, depth_admission, footprint_safe, observe_owners
)


class SupraObservationContract(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:128, :128]
        self.base = 0.8 + y * 0.0005 + x * 0.0001
        self.source_z = self.base + (x >= 64) * 0.13
        self.source = (self.source_z - 0.25) / 0.35
        self.trusted = np.ones(self.base.shape, dtype=bool)
        self.config = dict(highpass=11, boundary_radius=5, min_fit=1000)

    def test_aligned_two_layer_camera_z_is_retained(self):
        gate = depth_admission(self.source_z, self.source, self.trusted, **self.config)
        self.assertTrue(gate.keep.all())
        self.assertFalse(gate.rejected.any())
        self.assertAlmostEqual(gate.report["scale"], 0.35, places=8)
        self.assertAlmostEqual(gate.report["offset"], 0.25, places=8)

    def test_shifted_occlusion_band_cannot_leak(self):
        x = np.mgrid[:128, :128][1]
        geometry = self.base + (x >= 68) * 0.13
        gate = depth_admission(geometry, self.source, self.trusted, **self.config)
        bad = (x >= 64) & (x < 68)
        self.assertTrue(gate.rejected[bad].all())
        self.assertFalse(gate.rejected[~bad].any())
        self.assertEqual(gate.report["rejected_depth"], 128 * 4)

    def test_smooth_source_mesh_only_occluder_band(self):
        # Adversarial review: no source edge, only a geometry-only 20px
        # occluder. Local high-pass alone misses its broad interior.
        x = np.mgrid[:128, :128][1]
        bad = (x >= 50) & (x < 70)
        source = (self.base - 0.25) / 0.35
        geometry = self.base + bad * 0.13
        gate = depth_admission(geometry, source, self.trusted, **self.config)
        self.assertEqual(gate.report["source_edge_pixels"], 0)
        self.assertGreater(gate.report["mesh_edge_pixels"], 0)
        self.assertTrue(gate.rejected[bad].all())
        self.assertFalse(gate.rejected[~bad].any())
        self.assertEqual(gate.report["rejected_depth"], 2560)
        edge_only = depth_admission(geometry, source, self.trusted,
                                    strict_absolute=False, **self.config)
        self.assertLess(edge_only.report["rejected_depth"], 2560)

    def test_rejects_absolute_depth_mismatch_without_edges(self):
        # Smooth disagreement cannot be detected by a discontinuity-only
        # gate. This is a synthetic broad shape/depth mismatch, not proof
        # that either input depth is physically correct.
        y, x = np.mgrid[:128, :128]
        source = (self.base - 0.25) / 0.35
        bump = .08 * np.exp(-((x-64)**2 + (y-64)**2) / 125)
        gate = depth_admission(self.base+bump, source, self.trusted, **self.config)
        self.assertEqual(gate.report["source_edge_pixels"], 0)
        self.assertEqual(gate.report["mesh_edge_pixels"], 0)
        self.assertTrue(gate.rejected[64,64])
        self.assertFalse(gate.rejected[0,0])

    def test_footprint_explicit_roundoff_tolerance(self):
        keep = np.ones((4, 4), bool)
        keep[1,1] = False
        # Between [1,0] and [1,1], amount from unsafe pixel is exactly eps
        # (up to floating-point representation).
        uv = [[.125+0.5e-6/4, .375], [.125+2e-6/4, .375]]
        np.testing.assert_array_equal(footprint_safe(keep, uv), [True, False])
        np.testing.assert_array_equal(footprint_safe(keep, uv, tolerance=0), [False, False])

    def test_trusted_but_missing_depth_never_anchors(self):
        source = self.source.copy()
        mesh = self.source_z.copy()
        source[20:23, 20:23] = np.nan
        mesh[30:32, 30:32] = 0
        gate = depth_admission(mesh, source, self.trusted, **self.config)
        self.assertFalse(gate.keep[20:23, 20:23].any())
        self.assertFalse(gate.keep[30:32, 30:32].any())
        self.assertEqual(gate.report["invalid_or_missed"], 13)

    def test_refuses_unobservable_depth_fit(self):
        for geo, source in ((self.source_z, np.ones(self.base.shape)),
                            (np.ones(self.base.shape), self.source),
                            (self.source_z, -self.source + 10),
                            (self.source_z, np.full(self.base.shape, np.nan))):
            with self.subTest(source=source[0, 0]):
                with self.assertRaises(ObservationNotTrusted):
                    depth_admission(geo, source, self.trusted, **self.config)

    def test_refuses_low_overlap(self):
        mesh = self.source_z.copy()
        mesh[:, :85] = np.nan
        with self.assertRaisesRegex(ObservationNotTrusted, "insufficient paired"):
            depth_admission(mesh, self.source, self.trusted, **self.config)

    def test_refuses_incompatible_mask_and_resolution(self):
        with self.assertRaises(ObservationNotTrusted):
            depth_admission(self.source_z, self.source[:-1], self.trusted, **self.config)
        with self.assertRaises(ObservationNotTrusted):
            depth_admission(self.source_z, self.source, self.trusted.astype(np.uint8), **self.config)

    def test_footprint_matches_weight_semantics(self):
        # four-by-four, unsafe at [1,1], exact neighboring pixel-center allowed
        keep = np.ones((4, 4), bool)
        keep[1, 1] = False
        uv = [[.125,.375], [.25,.375], [.375,.375], [.125,.125],
              [0,0], [1,1], [-.0001,.5], [np.nan,.5], [.5, .5]]
        np.testing.assert_array_equal(footprint_safe(keep, uv),
                                      [True,False,False,True,True,True,False,False,False])

    def test_ray_filter_before_owner_dedup_and_center_footprint(self):
        keep = np.ones((4, 4), bool)
        keep[1, 1] = False
        rows = np.full((4, 4), -1)
        rows[1, 1] = 0             # only occluded ray for voxel 0
        rows[0, 0] = 1             # trusted ray for voxel 1
        rows[3, 3] = 1             # duplicate owner
        rows[0, 3] = 2             # safe ray but unsafe projected center
        rows[2, 2] = 3             # excluded by prior native geometry gate
        admitted = rows >= 0
        admitted[2, 2] = False
        uv = [[.125,.125],[.125,.125],[.5,.5],[.875,.875]]
        selected, receipt = observe_owners(rows, admitted, keep, uv)
        np.testing.assert_array_equal(selected,[False,True,False,False])
        self.assertEqual(receipt,dict(prior_rays=4,retained_rays=3,unique_before_footprint=2,rejected_footprint=1,observed_voxels=1))

    def test_owner_contract_rejects_outside_or_empty(self):
        for v in (-2, 2):
            rows = np.full((4,4), -1)
            rows[0,0] = v
            with self.assertRaisesRegex(ValueError,"outside"):
                observe_owners(rows, rows>=0, np.ones_like(rows,bool), [[.5,.5]])
        rows = np.full((4,4), -1)
        with self.assertRaises(ObservationNotTrusted):
            observe_owners(rows, rows>=0, np.ones_like(rows,bool), [[.5,.5]])

    def test_exact_pytorch_sampler_if_available(self):
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            self.skipTest("local NumPy oracle lane; no PyTorch")
        rng = np.random.default_rng(9)
        keep = rng.random((11,17)) > 0.18
        uv = rng.random((10000,2)).astype(np.float32)
        tensor = torch.from_numpy((~keep).astype(np.float32))[None,None]
        grid = torch.from_numpy(uv * 2 - 1)[None,None]
        g = F.grid_sample(tensor, grid, mode="bilinear", align_corners=False, padding_mode="border")[0,0,0].numpy()
        np.testing.assert_array_equal(footprint_safe(keep, uv),g <= 1e-6)


if __name__ == "__main__":
    unittest.main()
