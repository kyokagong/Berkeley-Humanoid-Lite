"""Regression tests for LingBot-v2 action-time padding loss."""

import os
import sys
import unittest
from pathlib import Path

import torch


LINGBOT_ROOT = Path(os.environ.get("LINGBOT_VLA_V2_PATH", "/data/kk/lingbot-vla-v2")).resolve()
if not LINGBOT_ROOT.is_dir():
    raise FileNotFoundError(f"LingBot-v2 repository not found: {LINGBOT_ROOT}")
sys.path.insert(0, str(LINGBOT_ROOT))

from lingbotvla.models.vla.lingbot_vla.utils import masked_action_loss  # noqa: E402


class MaskedActionLossTest(unittest.TestCase):
    def test_excludes_padded_times_and_canonical_dimensions(self) -> None:
        losses = torch.tensor(
            [[[1.0, 10.0, 100.0], [2.0, 20.0, 200.0], [4.0, 40.0, 400.0]]]
        )
        joint_mask = torch.tensor(
            [[[True, True, False], [True, True, False], [True, True, False]]]
        )
        action_is_pad = torch.tensor([[False, True, True]])

        loss, per_sample = masked_action_loss(
            losses,
            joint_mask=joint_mask,
            action_is_pad=action_is_pad,
            action_dim=3,
        )

        self.assertEqual(loss.item(), 5.5)
        self.assertEqual(per_sample.tolist(), [5.5])

    def test_repeats_time_and_joint_masks_together(self) -> None:
        losses = torch.ones((2, 2, 2))
        losses[0, 1] = 1000
        losses[1, 1] = 2000

        loss, per_sample = masked_action_loss(
            losses,
            joint_mask=torch.ones((1, 2, 2), dtype=torch.bool),
            action_is_pad=torch.tensor([[False, True]]),
            action_dim=2,
            batch_repeats=2,
        )

        self.assertEqual(loss.item(), 1.0)
        self.assertEqual(per_sample.tolist(), [1.0, 1.0])

    def test_masks_time_without_an_embodiment_mask(self) -> None:
        losses = torch.tensor([[[1.0, 3.0, 100.0], [20.0, 40.0, 200.0]]])

        loss, _ = masked_action_loss(
            losses,
            joint_mask=None,
            action_is_pad=torch.tensor([[False, True]]),
            action_dim=2,
        )

        self.assertEqual(loss.item(), 2.0)


if __name__ == "__main__":
    unittest.main()
