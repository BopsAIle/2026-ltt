"""Ablation switches added for the PrismLink-Lite paper.

Both switches must be pure feature-disablers: the default value reproduces the
behaviour the published benchmark was produced with.
"""
from __future__ import annotations

import unittest

import numpy as np
import torch

from prismlink_lite.structural import StructuralPairwiseEngine
from prismlink_lite.train import build_parser

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _toy_graph():
    """6 nodes, 2 relations. Node 5 is degree-0 so the P_type gate has something to zero."""
    train = np.array(
        [
            [0, 0, 1],
            [1, 0, 2],
            [2, 0, 3],
            [0, 1, 3],
            [3, 1, 4],
            [1, 1, 4],
        ],
        dtype=np.int64,
    )
    rng = np.random.RandomState(0)
    name_emb = rng.randn(6, 8).astype(np.float32)
    return train, name_emb


class TestUsePtypeSwitch(unittest.TestCase):
    def _channels(self, use_ptype: bool) -> torch.Tensor:
        train, name_emb = _toy_graph()
        eng = StructuralPairwiseEngine(
            6, 2, train, name_emb, device=DEV, knn_k=3, use_ptype=use_ptype
        )
        q_e = torch.tensor([0], dtype=torch.long, device=DEV)
        q_r = torch.tensor([0], dtype=torch.long, device=DEV)
        return eng.compute_static_channels(q_e, q_r).detach().float().cpu()

    def test_default_is_gated_and_switch_off_is_not(self):
        gated = self._channels(True)
        ungated = self._channels(False)
        # The gate multiplies by p_type in [0, 1]: ungated must dominate everywhere ...
        self.assertTrue(torch.all(ungated >= gated - 1e-6))
        # ... and must differ somewhere, otherwise the switch does nothing.
        self.assertGreater(float((ungated - gated).abs().max()), 1e-6)


class TestParserFlags(unittest.TestCase):
    def test_defaults_preserve_published_behaviour(self):
        a = build_parser().parse_args([])
        self.assertEqual(a.use_ptype, 1)
        self.assertEqual(a.fixed_blend, 0.0)

    def test_flags_are_accepted(self):
        a = build_parser().parse_args(["--use_ptype", "0", "--fixed_blend", "1.0"])
        self.assertEqual(a.use_ptype, 0)
        self.assertEqual(a.fixed_blend, 1.0)

    def test_pair_calib_defaults_on_and_can_be_switched_off(self):
        # `--stage3_steps 0` cannot express "channels kept but uncalibrated": it also skips the
        # Stage-3 blend selection, which leaves the channels switched off entirely. This flag
        # skips ONLY the OOF calibration.
        self.assertEqual(build_parser().parse_args([]).pair_calib, 1)
        self.assertEqual(build_parser().parse_args(["--pair_calib", "0"]).pair_calib, 0)


if __name__ == "__main__":
    unittest.main()
