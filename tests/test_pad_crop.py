import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


# The crop helper is independent of the pretrained model stack.
PadCrop = runpy.run_path(str(Path(__file__).resolve().parents[1] / "ThinkSound/data/utils.py"))["PadCrop"]


class PadCropTest(unittest.TestCase):
    def test_mono_waveform_matches_single_channel_input(self):
        crop = PadCrop(8, randomize=False)
        for length in (0, 3, 8, 15):
            with self.subTest(length=length):
                audio = torch.arange(length, dtype=torch.float64)
                expected = crop(audio.unsqueeze(0))[0]
                torch.testing.assert_close(crop(audio), expected)

    def test_offset_is_shared_across_leading_dimensions(self):
        audio = torch.arange(48).view(2, 2, 12)
        with patch("torch.randint", return_value=torch.tensor(3)):
            result = PadCrop(6)(audio)
        torch.testing.assert_close(result, audio[..., 3:9])
