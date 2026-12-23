import torch

from ThinkSound.inference.utils import audio_to_int16


def test_audio_export_is_independent_of_other_clips():
    quiet = torch.tensor([[0.25, -0.125], [0.0625, 0.0]])
    loud = quiet * 4
    batch = torch.stack([quiet, loud, torch.zeros_like(quiet)])

    result = audio_to_int16(batch)

    assert result.dtype == torch.int16
    assert result.shape == batch.shape
    assert torch.equal(result[0], audio_to_int16(quiet.unsqueeze(0))[0])
    assert result[0].tolist() == [[32767, -16383], [8191, 0]]
    assert torch.equal(result[1], result[0])
    assert torch.count_nonzero(result[2]) == 0
