"""Contracts for the real LingBot compatibility runner."""

import unittest

import torch

from scripts.vla.check_lingbot_compatibility import (
    validate_checkpoint_coverage,
    validate_optimizer_parameters,
)


class LingBotCompatibilityTest(unittest.TestCase):
    def test_optimizer_contains_exactly_the_trainable_parameters(self) -> None:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        model[0].requires_grad_(False)
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad))
        validate_optimizer_parameters(model, optimizer)

    def test_optimizer_rejects_frozen_parameters(self) -> None:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        model[0].requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters())
        with self.assertRaisesRegex(RuntimeError, "frozen"):
            validate_optimizer_parameters(model, optimizer)

    def test_checkpoint_allows_only_disabled_alignment_heads_as_extras(self) -> None:
        active = {"model.qwen.weight", "model.action.weight"}
        checkpoint = active | {"model.depth_align_head.weight"}
        self.assertEqual(
            validate_checkpoint_coverage(active, checkpoint),
            ["model.depth_align_head.weight"],
        )

    def test_checkpoint_rejects_missing_active_weights(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "missing active"):
            validate_checkpoint_coverage(
                {"model.qwen.weight", "model.action.weight"},
                {"model.qwen.weight"},
            )

    def test_checkpoint_rejects_unknown_extra_weights(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "unexpected non-alignment"):
            validate_checkpoint_coverage(
                {"model.qwen.weight"},
                {"model.qwen.weight", "model.unrelated.weight"},
            )


if __name__ == "__main__":
    unittest.main()
