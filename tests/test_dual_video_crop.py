import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


# The standalone crop helpers do not need the pretrained model stack.
utils = runpy.run_path(str(Path(__file__).resolve().parents[1] / "ThinkSound/data/utils.py"))


class DualVideoCropTests(unittest.TestCase):
    def test_dual_views_pad_only_missing_frames(self):
        crop = utils["PadCrop_DualVideo_Normalized_T"](8, 8, 4, randomize=False)
        audio = torch.arange(8).view(1, 8)
        short = torch.tensor([[11.0], [12.0]])
        long = torch.arange(12.0).view(6, 2)
        padded = torch.tensor([[11.0], [12.0], [0.0], [0.0]])
        for left, right, a, b in [(short, long, padded, long[:4]), (long, short, long[:4], padded)]:
            with self.subTest(left=len(left)):
                _, first, second, *_ = crop(audio, left.numpy(), right.numpy())
                torch.testing.assert_close(first, a)
                torch.testing.assert_close(second, b)

    def test_random_offset_fits_both_streams(self):
        crop = utils["PadCrop_DualVideo_Normalized_T"](8, 8, 4)
        audio = torch.arange(24).view(1, 24)
        long = torch.arange(12).view(12, 1)
        short = torch.arange(5).view(5, 1)
        with patch("random.randint", side_effect=lambda low, high: high):
            signal, first, second, *_ = crop(audio, long, short)
        torch.testing.assert_close(signal, audio[:, 2:10])
        torch.testing.assert_close(first, long[1:5])
        torch.testing.assert_close(second, short[1:5])


    def test_one_frame_view_does_not_repeat_its_only_frame(self):
        crop = utils["PadCrop_DualVideo_Normalized_T"](8, 8, 4)
        audio = torch.ones(1, 8)
        full = torch.ones(4, 3)
        _, first, second, *_ = crop(audio, full.numpy(), torch.tensor([[5.0]]).numpy())
        torch.testing.assert_close(first, full)
        torch.testing.assert_close(second, torch.tensor([[5.0], [0.0], [0.0], [0.0]]))
