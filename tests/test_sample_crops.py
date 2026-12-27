import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from ThinkSound.data.dataset import LocalDatasetConfig, SampleDataset
from ThinkSound.data.utils import PadCrop_Normalized_T


class SampleCropTests(unittest.TestCase):
    def test_image_and_hiera_crops_receive_the_video(self):
        with tempfile.TemporaryDirectory() as root:
            split = Path(root) / "split.txt"
            split.write_text("sample.wav\n", encoding="utf-8")
            (Path(root) / "sample.wav").touch()
            for mode, shape in (("video_image", (6, 3, 2, 4)), ("video_hiera", (6, 2, 4, 3))):
                frames = torch.arange(144).reshape(shape)
                for video in (frames, frames.numpy()):
                    with self.subTest(mode=mode, source=type(video).__name__):
                        config = LocalDatasetConfig("fixture", root, str(split),
                                                    custom_metadata_fn=lambda *_: {"video": video})
                        dataset = SampleDataset([config], sample_size=8, sample_rate=8,
                                                random_crop=False, input_type=mode, fps=4)
                        dataset.augs = None
                        with patch.object(dataset, "load_file", return_value=torch.zeros(2, 12)), \
                                patch("random.randrange", side_effect=AssertionError("unexpected retry")):
                            audio, info = dataset[0]
                        self.assertEqual(audio.shape, (2, 8))
                        torch.testing.assert_close(info["video"], frames[:4])
                        self.assertEqual(info["timestamps"][0], 0)

    def test_audio_crop_uses_constructor_default_unless_overridden(self):
        audio = torch.arange(12).view(1, 12)
        with patch("random.randint", return_value=4):
            crop = PadCrop_Normalized_T(8, 8, randomize=False)
            torch.testing.assert_close(crop(audio)[0], audio[:, :8])
            torch.testing.assert_close(crop(audio, randomize=True)[0], audio[:, 4:])
            crop = PadCrop_Normalized_T(8, 8)
            torch.testing.assert_close(crop(audio)[0], audio[:, 4:])
            torch.testing.assert_close(crop(audio, randomize=False)[0], audio[:, :8])
