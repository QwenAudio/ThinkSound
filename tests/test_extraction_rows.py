import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_utils.v2a_utils.audio_text_dataset import Audio_Text
from data_utils.v2a_utils.vggsound_224 import VGGSound


class ExtractionRowsTest(unittest.TestCase):
    def test_audio_and_video_use_the_same_manifest_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "clips.csv"
            manifest.write_text(
                "id,caption,caption_cot\n"
                "01,one,a\n02,two,b\n03,three,c\n04,four,d\n",
                encoding="utf-8",
            )
            (root / "02.pth").touch()

            with patch("data_utils.v2a_utils.vggsound_224.AutoProcessor.from_pretrained"):
                for loader in (Audio_Text, VGGSound):
                    for start, end, expected in (
                        (2, None, ["03", "04"]),
                        (None, 3, ["01", "03"]),
                        (1, 3, ["03"]),
                        (None, None, ["01", "03", "04"]),
                        (None, 0, []),
                    ):
                        with self.subTest(loader=loader.__name__, start=start, end=end):
                            dataset = loader(
                                root, tsv_path=manifest, save_dir=tmp,
                                start_row=start, end_row=end,
                            )
                            self.assertEqual(dataset.videos, expected)
                            self.assertEqual(len(dataset), len(expected))
