"""Compare unseen W8A8 renders, the original model and Kohaku reference audio."""

import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import kaldi_native_fbank as kaldi
import numpy as np
import onnxruntime as ort
import parselmouth
import soundfile as sf
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / ".cache/kohaku-sano"
sys.path.insert(0, str(ROOT / ".cache/ralomi"))
from inference import RalomiRecognizer


def at_rate(x, sr, out):
    g = math.gcd(sr, out)
    return resample_poly(x, out // g, sr // g).astype("float32")


def speaker(session, x, sr):
    opt = kaldi.FbankOptions()
    opt.frame_opts.dither = 0
    opt.mel_opts.num_bins = 80
    f = kaldi.OnlineFbank(opt)
    f.accept_waveform(16000, at_rate(x, sr, 16000))
    f.input_finished()
    a = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)])
    e = session.run(None, {"x": (a - a.mean(0))[None]})[0].flatten()
    return e / np.linalg.norm(e)


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, c in enumerate(a, 1):
        cur = [i]
        for j, d in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + int(c != d)))
        prev = cur
    return prev[-1]


def render(path, reading):
    data = subprocess.check_output([CACHE / "render", path, reading])
    return np.frombuffer(data, "<i2").astype("float32") / 32768, 22050


def main():
    torch.set_num_threads(2)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(
        str(CACHE / "speaker.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    ref_x, sr = sf.read(sys.argv[1], dtype="float32")
    if ref_x.ndim > 1:
        ref_x = ref_x.mean(1)
    ref = speaker(sess, ref_x, sr)
    asr = RalomiRecognizer(ROOT / ".cache/ralomi")
    rows = list(csv.DictReader((HERE / "phrases.tsv").open(), delimiter="\t"))
    metrics = []
    for idx, row in enumerate(rows):
        if row["split"] != "test":
            continue
        teacher = sf.read(CACHE / "teacher" / f"{idx}.wav", dtype="float32")
        target = speaker(sess, *teacher)
        for name, (x, hz) in [
            ("irodori", teacher),
            ("original", render(CACHE / "original.bin", row["reading"])),
            ("kohaku", render(HERE / "kohaku-int8.bin", row["reading"])),
        ]:
            out = CACHE / "audition"
            out.mkdir(exist_ok=True)
            sf.write(out / f"{idx}-{name}.wav", x, hz)
            e = speaker(sess, x, hz)
            pitch = (
                parselmouth.Sound(x, hz)
                .to_pitch(pitch_floor=65, pitch_ceiling=650)
                .selected_array["frequency"]
            )
            said = asr.transcribe(hz, x)
            norm = lambda s: re.sub(r"[。、！？ー? #]", "", s).replace("を", "お")
            a, b = norm(row["reading"]), norm(said)
            metrics.append(
                {
                    "index": idx,
                    "model": name,
                    "text": row["text"],
                    "asr": said,
                    "edits": distance(a, b),
                    "chars": len(a),
                    "reference_cos": float(e @ ref),
                    "teacher_cos": float(e @ target),
                    "pitch": float(np.median(pitch[pitch > 0]))
                    if np.any(pitch)
                    else None,
                    "clipped": float((np.abs(x) > 0.998).mean()),
                }
            )
    for m in ("irodori", "original", "kohaku"):
        a = [v for v in metrics if v["model"] == m]
        print(
            m,
            {
                k: round(np.mean([v[k] for v in a]), 3)
                for k in ("reference_cos", "teacher_cos", "pitch", "clipped")
            },
            "CER",
            round(sum(v["edits"] for v in a) / sum(v["chars"] for v in a), 3),
            flush=True,
        )
    (CACHE / "eval.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
