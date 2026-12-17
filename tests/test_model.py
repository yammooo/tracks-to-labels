import unittest

try:
    import torch
    from tracklabel.model import build_model, collate_tracks
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


def _expected_checkpoint_shapes():
    shapes = {
        "geometry.0.weight": (64, 20), "geometry.0.bias": (64,),
        "geometry.2.weight": (64, 64), "geometry.2.bias": (64,),
        "geometry_norm.weight": (64,), "geometry_norm.bias": (64,),
        "rgb.seed": (1, 128), "rgb.seed_norm.weight": (128,), "rgb.seed_norm.bias": (128,),
        "rgb.q.weight": (128, 128), "rgb.k.weight": (128, 128),
        "rgb.v.weight": (128, 128), "rgb.out.weight": (128, 128),
        "rgb.norm_ffn.weight": (128,), "rgb.norm_ffn.bias": (128,),
        "rgb.ffn.0.weight": (512, 128), "rgb.ffn.0.bias": (512,),
        "rgb.ffn.3.weight": (128, 512), "rgb.ffn.3.bias": (128,),
        "rgb.feature_norm.weight": (768,), "rgb.feature_norm.bias": (768,),
        "rgb.project.weight": (128, 772), "rgb.project.bias": (128,),
        "rgb.token_norm.weight": (128,), "rgb.token_norm.bias": (128,),
        "rgb_norm.weight": (128,), "rgb_norm.bias": (128,),
        "lidar.seed": (1, 128), "lidar.level": (2, 128),
        "lidar.seed_norm.weight": (128,), "lidar.seed_norm.bias": (128,),
        "lidar.q.weight": (128, 128), "lidar.k.weight": (128, 128),
        "lidar.v.weight": (128, 128), "lidar.out.weight": (128, 128),
        "lidar.norm_ffn.weight": (128,), "lidar.norm_ffn.bias": (128,),
        "lidar.ffn.0.weight": (512, 128), "lidar.ffn.0.bias": (512,),
        "lidar.ffn.3.weight": (128, 512), "lidar.ffn.3.bias": (128,),
        "lidar.stage3_norm.weight": (72,), "lidar.stage3_norm.bias": (72,),
        "lidar.stage5_norm.weight": (216,), "lidar.stage5_norm.bias": (216,),
        "lidar.stage3.weight": (128, 77), "lidar.stage3.bias": (128,),
        "lidar.stage5.weight": (128, 221), "lidar.stage5.bias": (128,),
        "lidar.token_norm.weight": (128,), "lidar.token_norm.bias": (128,),
        "lidar_norm.weight": (128,), "lidar_norm.bias": (128,),
        "fusion.weight": (128, 323), "fusion.bias": (128,),
        "temporal.lstm.weight_ih_l0": (384, 128),
        "temporal.lstm.weight_hh_l0": (384, 96),
        "temporal.lstm.bias_ih_l0": (384,), "temporal.lstm.bias_hh_l0": (384,),
        "temporal.lstm.weight_ih_l0_reverse": (384, 128),
        "temporal.lstm.weight_hh_l0_reverse": (384, 96),
        "temporal.lstm.bias_ih_l0_reverse": (384,),
        "temporal.lstm.bias_hh_l0_reverse": (384,),
        "temporal.projection.weight": (128, 192), "temporal.projection.bias": (128,),
        "final_norm.weight": (128,), "final_norm.bias": (128,),
        "head.weight": (4, 128), "head.bias": (4,),
    }
    return shapes


def _empty(width):
    return torch.empty((0, width), dtype=torch.float16)


def _sample(length, rgb_valid, lidar_valid, arm="g-rgb-utonia"):
    geometry = torch.randn(length, 20, dtype=torch.float32)
    flags_full = torch.stack((torch.ones(length), torch.tensor(rgb_valid).float(),
                              torch.tensor(lidar_valid).float()), -1)
    rgb = [torch.randn(256, 772, dtype=torch.float16) if present else _empty(772)
           for present in rgb_valid]
    stage3, stage5 = [], []
    for index, present in enumerate(lidar_valid):
        # A valid frame can have tokens at only one of Tiny-Utonia's two readout levels.
        stage3.append(torch.randn(4, 77, dtype=torch.float16) if present and index != 2 else _empty(77))
        stage5.append(torch.randn(2, 221, dtype=torch.float16) if present else _empty(221))
    sample = {
        "geometry": geometry,
        "targets": torch.zeros(length, dtype=torch.int64),
        "gt_valid": torch.ones(length, dtype=torch.bool),
        "locator": f"track-{length}",
        "prediction_metadata": {"group": "scene"},
    }
    indices = {"g": (0,), "g-rgb": (0, 1), "g-utonia": (0, 2),
               "g-rgb-utonia": (0, 1, 2)}[arm]
    sample["flags"] = flags_full[:, indices]
    if "rgb" in arm:
        sample["rgb_frames"] = rgb
    if "utonia" in arm:
        sample["lidar_levels"] = (stage3, stage5)
    return sample


@unittest.skipIf(torch is None, "PyTorch is an optional dependency for CPU replay")
class MultimodalLabelerTests(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "frame_chunk": 2,
            "frame_tokens": 512,
            "ordinary_tokens": 2048,
            "fold_single_query": True,
            "sort_frames_by_tokens": True,
        }

    def test_state_dict_matches_road_checkpoint_layout(self):
        model = build_model(self.profile)
        actual = {name: tuple(value.shape) for name, value in model.state_dict().items()}
        self.assertEqual(actual, _expected_checkpoint_shapes())
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 782660)

    def test_seeded_full_model_logits_match_road_inference(self):
        torch.manual_seed(918)
        model = build_model(self.profile).eval()
        with torch.inference_mode():
            batch = collate_tracks([_sample(1, [True], [True])])
            logits = model(batch)
            export_logits, features = model(batch, return_features=True)
            self.assertEqual(tuple(features.shape), (1, 1, 128))
            self.assertTrue(torch.equal(logits, export_logits))
            self.assertTrue(torch.equal(export_logits, model.head(features)))
        torch.testing.assert_close(
            logits.flatten(),
            torch.tensor([-0.8117544055, 0.7909216881, 0.7134037018, -0.0685233995]),
            rtol=0., atol=2e-6)

    def test_arm_and_temporal_parameter_counts(self):
        expected = {"g": 213124, "g-rgb": 528516,
                    "g-utonia": 467268, "g-rgb-utonia": 782660}
        for arm, count in expected.items():
            with self.subTest(arm=arm):
                model = build_model(self.profile, arm=arm)
                self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), count)
        framewise = build_model(self.profile, temporal="framewise-mlp")
        self.assertEqual(sum(parameter.numel() for parameter in framewise.parameters()), 782663)
        self.assertIn("temporal.layers.0.weight", framewise.state_dict())
        self.assertNotIn("temporal.lstm.weight_ih_l0", framewise.state_dict())

    def test_framewise_model_accepts_track_only_arm(self):
        sample = _sample(2, [False, False], [False, False], arm="g")
        model = build_model(self.profile, arm="g", temporal="framewise-mlp").eval()
        with torch.inference_mode():
            logits = model(collate_tracks([sample]))
        self.assertEqual(tuple(logits.shape), (1, 2, 4))

    def test_framewise_initialization_preserves_other_seeded_weights(self):
        torch.manual_seed(404)
        bilstm = build_model(self.profile)
        torch.manual_seed(404)
        framewise = build_model(self.profile, temporal="framewise-mlp")
        for name, value in bilstm.state_dict().items():
            if not name.startswith("temporal."):
                self.assertTrue(torch.equal(value, framewise.state_dict()[name]), name)

    def test_optional_branch_batches_match_each_arm(self):
        cases = (("g", False, False), ("g-rgb", True, False), ("g-utonia", False, True))
        for arm, use_rgb, use_lidar in cases:
            with self.subTest(arm=arm):
                samples = [_sample(2, [True, False], [True, False], arm),
                           _sample(1, [False], [False], arm)]
                batch = collate_tracks(samples)
                self.assertEqual("rgb_frames" in batch, use_rgb)
                self.assertEqual("lidar_levels" in batch, use_lidar)
                logits = build_model(self.profile, arm=arm).eval()(batch)
                self.assertEqual(tuple(logits.shape), (2, 2, 4))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertTrue(torch.equal(logits[1, 1], torch.zeros(4)))

    def test_spatial_recomputation_preserves_dropout_output_and_gradients(self):
        profile = dict(self.profile, ordinary_tokens=1)
        batch = collate_tracks([_sample(2, [True, True], [True, True])])
        model = build_model(profile).train()

        torch.manual_seed(2718)
        ordinary = model(batch, mode="ordinary")
        ordinary.square().mean().backward()
        ordinary_grad = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if name in {"rgb.seed", "lidar.seed", "fusion.weight", "head.weight"}
        }

        model.zero_grad(set_to_none=True)
        torch.manual_seed(2718)
        recomputed = model(batch, mode="recompute")
        recomputed.square().mean().backward()
        torch.testing.assert_close(recomputed, ordinary, rtol=1e-6, atol=1e-7)
        for name, expected in ordinary_grad.items():
            torch.testing.assert_close(dict(model.named_parameters())[name].grad, expected,
                                       rtol=2e-5, atol=2e-7)

    def test_forward_handles_missing_modalities_padding_and_execution_profiles(self):
        torch.manual_seed(7)
        samples = [
            _sample(3, [True, False, False], [True, False, True]),
            _sample(2, [False, True], [False, False]),
        ]
        batch = collate_tracks(samples)
        model = build_model(self.profile).eval()
        with torch.inference_mode():
            folded_packed = model(batch)
            model.rgb.folded_attention = False
            model.lidar.folded_attention = False
            model.pack_lidar_projection = True
            model.sort_frames_by_tokens = False
            unpacked = model(batch)

        self.assertEqual(tuple(folded_packed.shape), (2, 3, 4))
        self.assertTrue(torch.isfinite(folded_packed).all())
        self.assertTrue(torch.equal(folded_packed[1, 2], torch.zeros(4)))
        torch.testing.assert_close(folded_packed, unpacked, rtol=2e-5, atol=2e-6)
        self.assertEqual(batch["targets"].shape, (2, 3))
        self.assertEqual(batch["locators"], ["track-3", "track-2"])

    def test_collation_allows_inference_samples_without_labels(self):
        sample = _sample(1, [False], [False])
        sample.pop("targets")
        sample.pop("gt_valid")
        batch = collate_tracks([sample])
        self.assertNotIn("targets", batch)
        self.assertNotIn("gt_valid", batch)
        self.assertEqual(batch["lengths"].tolist(), [1])


if __name__ == "__main__":
    unittest.main()
