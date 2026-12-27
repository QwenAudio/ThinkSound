import tempfile
import unittest
from pathlib import Path

from ThinkSound.data.datamodule import DataModule


class DataModuleSetupTest(unittest.TestCase):
    def test_dataset_options_across_stages(self):
        with tempfile.TemporaryDirectory() as root:
            split = Path(root) / "split.txt"
            split.write_text("example.npz\n")
            entries = [{"id": "tiny", "path": root, "split_path": str(split)}]
            config = dict(
                datasets=entries,
                audio_datasets=entries,
                video_datasets=entries,
                val_datasets=entries,
                test_datasets=entries,
                input_type="video",
                fps=6,
            )
            for kind in ("audio_dir", "latent_dir", "video_dataset", "multimodal_dir"):
                with self.subTest(dataset_type=kind):
                    module = DataModule(
                        dict(config, dataset_type=kind),
                        batch_size=1,
                        test_batch_size=1,
                        sample_size=16000,
                        sample_rate=8000,
                        latent_length=37,
                    )
                    module.setup("fit")
                    module.setup("validate")
                    module.setup("predict")
                    train = module.video_set if kind == "multimodal_dir" else module.train_set
                    for dataset in (train, module.val_set, module.test_set):
                        self.assertEqual(len(dataset), 1)
                        if kind == "audio_dir":
                            self.assertEqual(dataset.pad_crop.n_frames, 12)
                        elif kind in ("video_dataset", "multimodal_dir"):
                            self.assertEqual(dataset.latent_length, 37)
