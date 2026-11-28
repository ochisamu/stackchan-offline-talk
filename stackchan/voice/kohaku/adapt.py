"""Adapt the released sanoTTS decoder to locally generated Kohaku speech."""

import argparse
import copy
import csv
import ctypes
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf
import torch
from scipy.fft import dct
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
UP = ROOT / "third_party/sanoTTS-jp"
CACHE = ROOT / ".cache/kohaku-sano"
sys.path[:0] = [str(UP / "src"), str(UP / "scripts")]
from export_c_weights import (
    DT_F32,
    DT_I8,
    DT_SCALE,
    Writer,
    pack_conv_v2,
    quantize_tensor,
)
from saanotts_jp._param_reference import Decoder
from synthesize_student import load_student

SR, HOP = 22050, 256
BASE_HASH = "be5bf3f586cc6de741f91063fcf06e0b4a47ffce7f9e27cf5bd32e39fbfadcc6"
DEVICE = "cuda"
torch.set_num_threads(2)


def ids_for(reading):
    lib = ctypes.CDLL(str(CACHE / "g2p.so"))
    buf = (ctypes.c_int32 * 350)()
    size = ctypes.c_int32(0)
    text = reading.translate(str.maketrans("。、！？", "###?")).encode()
    if lib.saan_g2p(text, len(text), buf, 350, ctypes.byref(size), None):
        raise ValueError(reading)
    return torch.tensor(buf[: size.value], device=DEVICE)[None, :]


def mel_filter(n, bands):
    hz = lambda x: 700 * (10 ** (x / 2595) - 1)
    edges = hz(np.linspace(0, 2595 * np.log10(1 + (SR / 2) / 700), bands + 2))
    f = np.arange(n // 2 + 1) * SR / n
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return torch.tensor(
        np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid))),
        dtype=torch.float32,
        device=DEVICE,
    )


BANK = {n: mel_filter(n, 64) for n in (512, 1024, 2048)}
WINDOW = {n: torch.hann_window(n, device=DEVICE) for n in BANK}


def spectral(y, n):
    return (
        torch.stft(y, n, HOP, n, WINDOW[n], return_complex=True).abs().clamp_min(1e-5)
    )


def align(source, target):
    # Cepstral normalization reduces dependence of alignment on voice timbre.
    def features(y):
        logmel = (BANK[1024] @ spectral(y, 1024)).clamp_min(0.012).log().cpu().numpy()
        c = dct(logmel, axis=0, norm="ortho")[1:19]
        c = (c - c.mean(1, keepdims=True)) / c.std(1, keepdims=True).clip(0.5)
        return np.concatenate([c, np.gradient(c, axis=1)], axis=0).T

    a, b = features(source), features(target)
    cost = cdist(a, b) / math.sqrt(a.shape[1])
    m, n = cost.shape
    score = np.full((m + 1, n + 1), np.inf)
    score[0, 0] = 0
    parent = np.zeros((m, n), np.int8)
    for i in range(m):
        # Allow natural deviations from a linear duration ratio.
        for j in range(
            max(0, int((i / m - 0.32) * n)), min(n, int((i / m + 0.32) * n) + 2)
        ):
            v = (score[i, j], score[i, j + 1] + 0.42, score[i + 1, j] + 0.42)
            k = 0 if v[0] <= min(v[1:]) else 1 if v[1] <= v[2] else 2
            parent[i, j] = k
            score[i + 1, j + 1] = cost[i, j] + v[k]
    if not np.isfinite(score[m, n]):
        raise ValueError("No DTW path")
    i, j = m - 1, n - 1
    path = [[] for _ in range(n)]
    while i >= 0 and j >= 0:
        path[j].append(i)
        step = parent[i, j]
        if step != 2:
            i -= 1
        if step != 1:
            j -= 1
    return np.array([np.mean(x) for x in path])


def export(models, path):
    out = Writer()
    for name, model in zip(("duration", "acoustic", "decoder"), models, strict=True):
        for key, val in model.cpu().state_dict().items():
            full = name + "." + key
            if val.dim() >= 2 and "emb" not in key and "pos" not in key:
                q, scale = quantize_tensor(val)
                out.add(full, pack_conv_v2(q, *val.shape), DT_I8, dims=tuple(val.shape))
                out.add(full + ".scale", scale, DT_SCALE)
            else:
                out.add(full, val.numpy().astype(np.float32), DT_F32)
    return out.write(path)


def prepare(models):
    dur, acoustic, dec = models
    prepared = []
    with (Path(__file__).parent / "phrases.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for index, row in enumerate(rows):
        key = ids_for(row["reading"])
        d = (dur(key).exp() * 1.2187).round().clamp(1, 80).long()
        source = Decoder.istft(*dec(acoustic(key, d)))[0]
        raw, sr = sf.read(CACHE / "teacher" / f"{index}.wav", dtype="float32")
        g = math.gcd(sr, SR)
        raw = resample_poly(raw, SR // g, sr // g).astype("float32")
        # Reference engine can leave silence beyond the last spoken sound.
        peak = np.max(abs(raw))
        active = np.flatnonzero(abs(raw) > max(0.004, peak * 0.025))
        raw = raw[max(int(active[0]) - 512, 0) : min(int(active[-1]) + 1024, len(raw))]
        target = torch.from_numpy(raw[: len(raw) // HOP * HOP]).to(DEVICE)
        # Preserve dynamics but match loudness across training utterances.
        target = target * (0.10 / target.square().mean().sqrt().clamp_min(0.02)).clamp(
            0.5, 2
        )
        if len(target) < 60 * HOP:
            print("Excluded short teacher", index, len(target) / SR, flush=True)
            continue
        mapping = align(source, target)[:-1]
        frames = len(mapping)
        boundaries = np.searchsorted(mapping, np.cumsum(d.cpu().numpy()[0])[:-1])
        # Allocate at least one frame per deployed G2P token, including padding.
        cuts = [0]
        for k, bound in enumerate(boundaries):
            cuts.append(
                min(max(int(bound), cuts[-1] + 1), frames - (len(boundaries) - k))
            )
        ds = np.diff([*cuts, frames])
        if ds.max() > 80:
            print("Excluded long alignment", index, int(ds.max()), flush=True)
            continue
        c = acoustic(key, torch.tensor(ds, device=DEVICE)[None])[0]
        # Keep training, validation and final listening sentences disjoint.
        split = (
            row["split"]
            if row["split"] == "test"
            else ("valid" if index % 9 == 0 else "train")
        )
        prepared.append((split, c, target))
    return prepared


def batch(items, rng, count, length):
    cs, ys = [], []
    for _ in range(count):
        c, y = rng.choice(items)
        offset = rng.randrange(c.shape[-1] - length + 1)
        cs.append(c[:, offset : offset + length])
        ys.append(y[offset * HOP : (offset + length) * HOP])
    return torch.stack(cs), torch.stack(ys)


def loss_for(dec, c, y):
    pred = Decoder.istft(*dec(c))
    # Exclude edges where the training crop and continuous decoder see different context.
    pred = pred[:, 4 * HOP : -4 * HOP]
    y = y[:, 4 * HOP : -4 * HOP]
    loss = 0
    for n, bank in BANK.items():
        a = spectral(pred, n)
        b = spectral(y, n)
        lm_a = (bank @ a).clamp_min(0.03).log()
        lm_b = (bank @ b).clamp_min(0.03).log()
        loss += F.l1_loss(lm_a, lm_b) + 0.35 * F.l1_loss(lm_a.mean(-1), lm_b.mean(-1))
        loss += 0.25 * F.l1_loss((a + 0.06).log(), (b + 0.06).log())
    return loss / len(BANK)


def pitch_loss(wav, target):
    # Supervise periodicity only where Praat detects voicing in the aligned reference.
    width, step = 768, 512
    frames = wav.unfold(1, width, step)
    positions = (np.arange(frames.shape[1]) * step + width / 2) / SR
    pitches = []
    for y in target.detach().cpu().numpy():
        pitch = parselmouth.Sound(y, SR).to_pitch(
            time_step=0.01, pitch_floor=100, pitch_ceiling=520
        )
        hz = pitch.selected_array["frequency"]
        nearest = (
            np.rint((positions - pitch.x1) / pitch.dx).astype(int).clip(0, len(hz) - 1)
        )
        pitches.append(hz[nearest])
    hz = torch.as_tensor(np.stack(pitches), device=wav.device, dtype=wav.dtype)
    lag = (SR / hz.clamp_min(100)).round().long()
    t = torch.arange(480, device=wav.device)[None, None, :]
    x = frames[:, :, :480]
    z = frames.gather(2, lag[:, :, None] + t)
    similarity = F.cosine_similarity(
        x - x.mean(-1, keepdim=True), z - z.mean(-1, keepdim=True), dim=-1
    )
    voiced = (hz > 0).float()
    return ((1 - similarity) * voiced).sum() / voiced.sum().clamp_min(1)


def guided_loss(decoder, original, voice, c, y, voice_target):
    generated = Decoder.istft(*decoder(c))
    with torch.no_grad():
        anchor = Decoder.istft(*original(c))

    def envelope(wav):
        return (BANK[1024] @ spectral(wav, 1024)).clamp_min(0.10).log()

    current = envelope(generated)
    base = envelope(anchor)
    # Retain changes across time (vowels, consonants, pauses) while allowing
    # the average vocal tract spectrum to move towards the new speaker.
    content = F.l1_loss(
        current - current.mean(-1, keepdim=True), base - base.mean(-1, keepdim=True)
    )
    tone = 1 - (voice(generated) * voice_target).sum(1).mean()
    return (
        0.55 * loss_for(decoder, c, y)
        + 0.65 * content
        + 2.8 * tone
        + 0.65 * pitch_loss(generated, y)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--reference", type=Path, required=True)
    args = p.parse_args()
    base = CACHE / "base.pt"
    if hashlib.sha256(base.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Wrong base")
    dur, acoustic, decoder, _ = load_student(str(base), DEVICE)
    models = (dur, acoustic, decoder)
    torch.manual_seed(24)
    rng = random.Random(24)
    with torch.no_grad():
        data = prepare(models)
    train = [(c, y) for s, c, y in data if s == "train"]
    valid = [(c, y) for s, c, y in data if s == "valid"]
    fixed = batch(valid, random.Random(79), 24, 60)
    print(
        "splits",
        {s: sum(k == s for k, _, _ in data) for s in ("train", "valid", "test")},
        flush=True,
    )
    from speaker_loss import VoiceEncoder

    voice = VoiceEncoder().to(DEVICE).eval()
    original = copy.deepcopy(decoder).eval().requires_grad_(False)
    with torch.no_grad():
        centroid = F.normalize(
            torch.cat([voice(y[None]) for _, y in train]).mean(0, keepdim=True), dim=1
        )
        ref, sr = sf.read(args.reference, dtype="float32")
        if ref.ndim > 1:
            ref = ref.mean(1)
        g = math.gcd(sr, SR)
        ref = torch.from_numpy(resample_poly(ref, SR // g, sr // g)).to(DEVICE)
        ref_emb = F.normalize(
            voice(ref.unfold(0, SR * 2, SR)).mean(0, keepdim=True), dim=1
        )
        centroid = F.normalize(0.50 * centroid + 0.50 * ref_emb, dim=1)
    opt = torch.optim.AdamW(decoder.parameters(), lr=0.000065, weight_decay=0)
    best = float("inf")
    history = []
    for step in range(args.steps + 1):
        if step % 25 == 0:
            with torch.no_grad():
                score = guided_loss(decoder, original, voice, *fixed, centroid).item()
            history.append((step, score))
            print(step, round(score, 4), flush=True)
            if score < best:
                best = score
                torch.save(decoder.state_dict(), CACHE / "best.pt")
        if step == args.steps:
            break
        opt.zero_grad(set_to_none=True)
        c, y = batch(train, rng, 6, 60)
        loss = guided_loss(decoder, original, voice, c, y, centroid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 3)
        opt.step()
    decoder.load_state_dict(torch.load(CACHE / "best.pt", weights_only=True))
    # Select interpolation once on eight validation sentences before W8A8 export.
    decoder.cpu()
    baseline = original.cpu().state_dict()
    decoder.load_state_dict(
        {k: torch.lerp(baseline[k], v, 0.72) for k, v in decoder.state_dict().items()}
    )
    out = Path(__file__).parent
    meta = export(models, out / "kohaku-int8.bin")
    print(meta, flush=True)
    (CACHE / "validation.json").write_text(json.dumps(history))


if __name__ == "__main__":
    main()
