"""Tiny actual CPU checks of the live world-model prediction boundary.

No agent construction, training, sensory data, GPU, or benchmark execution.
"""
from unittest import TestCase, main
from unittest.mock import patch

import torch
import torch.nn.functional as F

from core.cognition import world_model
from core.cognition.world_model import LatentWorldModelAndACC
from core.world_model import LatentWorldModelAndACC as HistoricalWorldModel


def compare(predicted, observed):
    # The boundary method does not use model parameters. Exercise the actual
    # implementation without allocating a world model or consuming RNG state.
    return LatentWorldModelAndACC.compute_prediction_error(None, predicted, observed)


class PredictionErrorBoundaryTests(TestCase):
    def test_valid_loss_is_exactly_original_and_alias_is_unchanged(self):
        self.assertIs(HistoricalWorldModel, LatentWorldModelAndACC)
        for dtype in (torch.float32, torch.float64):
            left = torch.tensor([[1., -2., 3.], [4., 0., -1.]], dtype=dtype).T
            right = torch.tensor([[0., 1., 2.], [3., -1., 0.]], dtype=dtype).T
            self.assertFalse(left.is_contiguous())
            for predicted, observed in ((left, right), (left[:, 0], right[:, 0]),
                                        (left[0, 0], right[0, 0])):
                with self.subTest(dtype=dtype, shape=tuple(predicted.shape)):
                    expected = F.mse_loss(predicted, observed).item()
                    original = F.mse_loss
                    with patch.object(world_model.F, "mse_loss", wraps=original) as loss:
                        self.assertEqual(compare(predicted, observed), expected)
                        loss.assert_called_once()
                        args = loss.call_args.args
                        self.assertIs(args[0], predicted)
                        self.assertIs(args[1], observed)
                    self.assertIs(type(expected), float)
            self.assertEqual(compare(left, left), 0.0)

    def test_absent_pair_retains_zero_without_a_loss_call(self):
        observed = torch.tensor([[1., 2.]])
        with patch.object(world_model.F, "mse_loss", side_effect=AssertionError("no pair")):
            self.assertEqual(compare(None, observed), 0.0)
            self.assertEqual(compare(observed, None), 0.0)
            self.assertEqual(compare(None, None), 0.0)

    def test_stale_broadcastable_shapes_fail_before_mse(self):
        prior = torch.zeros((1, 3))
        observed = torch.zeros((2, 3))
        with patch.object(world_model.F, "mse_loss", side_effect=AssertionError("must not broadcast")):
            for a, b in ((prior, observed), (observed, prior),
                         (torch.zeros((2, 1)), torch.zeros((2, 3)))):
                with self.subTest(a=tuple(a.shape), b=tuple(b.shape)):
                    with self.assertRaisesRegex(ValueError, "shapes must match exactly"):
                        compare(a, b)

    def test_invalid_pair_types_dtype_device_and_empty_fail_before_mse(self):
        x = torch.zeros((2, 3), dtype=torch.float32)
        # A meta tensor requires no GPU and detects device mismatch before any
        # numerical operation. No actual meta computation is attempted.
        meta = torch.empty(x.shape, dtype=x.dtype, device="meta")
        cases = (
            (x.tolist(), x, TypeError, "must be tensors"),
            (x.to(torch.int64), x, TypeError, "floating-point tensors"),
            (x, x.to(torch.float64), ValueError, "same dtype"),
            (x, meta, ValueError, "same device"),
            (torch.empty((0, 3)), torch.empty((0, 3)), ValueError, "must not be empty"),
        )
        with patch.object(world_model.F, "mse_loss", side_effect=AssertionError("invalid pair")):
            for a, b, error, message in cases:
                with self.subTest(reason=message):
                    with self.assertRaisesRegex(error, message):
                        compare(a, b)

    def test_nonfinite_pair_or_finite_input_overflow_refuses(self):
        finite = torch.zeros((1, 2), dtype=torch.float32)
        for bad in (float("nan"), float("inf"), float("-inf")):
            corrupt = torch.tensor([[bad, 0.]], dtype=finite.dtype)
            for predicted, observed in ((corrupt, finite), (finite, corrupt)):
                with self.subTest(value=bad, reversed=predicted is finite):
                    with self.assertRaisesRegex(ValueError, "prediction error must be finite"):
                        compare(predicted, observed)
        huge = torch.full_like(finite, torch.finfo(finite.dtype).max)
        self.assertTrue(torch.isfinite(huge).all())
        with self.assertRaisesRegex(ValueError, "prediction error must be finite"):
            compare(huge, finite)

    def test_scalar_metric_does_not_change_autograd_or_operands(self):
        predicted = torch.tensor([[1., 2.]], requires_grad=True)
        observed = torch.tensor([[3., 4.]], requires_grad=True)
        before = (predicted.detach().clone(), observed.detach().clone())
        expected = F.mse_loss(predicted, observed).item()
        self.assertEqual(compare(predicted, observed), expected)
        self.assertIsNone(predicted.grad)
        self.assertIsNone(observed.grad)
        self.assertTrue(predicted.requires_grad and observed.requires_grad)
        self.assertTrue(torch.equal(predicted.detach(), before[0]))
        self.assertTrue(torch.equal(observed.detach(), before[1]))


if __name__ == "__main__":
    main()
