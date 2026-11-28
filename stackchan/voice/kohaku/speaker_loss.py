"""A frozen CAMPPlus encoder guides the timbre; the ESP model never loads it."""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

CACHE = Path(__file__).resolve().parents[3] / ".cache/kohaku-sano"
sys.path.insert(0, str(CACHE / "3d"))
from speakerlab.models.campplus.DTDNN import CAMPPlus


class VoiceEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = CAMPPlus(embedding_size=192, memory_efficient=False)
        self.net.load_state_dict(
            torch.load(
                CACHE / "campplus_cn_common.bin", map_location="cpu", weights_only=True
            )
        )
        self.net.eval().requires_grad_(False)
        self.register_buffer("window", torch.hann_window(400, periodic=False).pow(0.85))
        mel = lambda hz: 1127 * torch.log1p(hz / 700)
        edges = torch.linspace(mel(torch.tensor(20.0)), mel(torch.tensor(8000.0)), 82)
        bins = mel(torch.arange(257) * 16000 / 512)
        self.register_buffer(
            "bank",
            torch.minimum(
                (bins - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
                (edges[2:, None] - bins) / (edges[2:, None] - edges[1:-1, None]),
            ).clamp_min(0),
        )

    def forward(self, wav):
        # Mean normalization after filterbank projection matches the speaker model.
        wav = F.interpolate(
            wav[:, None],
            size=round(wav.shape[-1] * 16000 / 22050),
            mode="linear",
            align_corners=False,
        )[:, 0]
        frame = wav.unfold(1, 400, 160)
        frame = frame - frame.mean(-1, keepdim=True)
        frame = frame - 0.97 * F.pad(frame[:, :, :-1], (1, 0), mode="replicate")
        power = torch.fft.rfft(frame * self.window, n=512).abs().square()
        features = (power @ self.bank.T).clamp_min(1e-10).log()
        features = features - features.mean(1, keepdim=True)
        return F.normalize(self.net(features), dim=1)
