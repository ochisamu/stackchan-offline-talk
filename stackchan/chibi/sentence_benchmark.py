"""Run paired K151 sentence tests, retain USB PCM and estimate the first pause."""

import argparse
import array
import json
import re
import sys
import time
import wave
from pathlib import Path

RATE = 24000
STEP = 5
SIZE = RATE * STEP // 1000


def intervals(pcm, db=-40):
    """Voice intervals in 5 ms frames, requiring 3 active frames in a 5-frame window."""
    samples = array.array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    threshold = SIZE * 32768**2 * 10**(db / 10)
    active = [sum(x*x for x in samples[i:i+SIZE]) > threshold
              for i in range(0, len(samples), SIZE)]
    voice = [i for i, on in enumerate(active) if on and sum(active[max(i-2, 0):i+3]) >= 3]
    if not voice:
        raise ValueError("No voiced frames")
    gaps = [((a+1)*STEP, b*STEP) for a, b in zip(voice, voice[1:]) if b > a+1]
    return voice[0]*STEP, gaps


def analyze(log, pcm):
    def value(label, default=None):
        match = re.search(re.escape(label) + r"(-?\d+)", log)
        return int(match[1]) if match else default

    first = value("CHIBI_FIRST_QUEUE_MS:")
    if first is None:
        raise ValueError("No first queue event")
    prefix = value("JOIN:prefix=")
    lead = value("lead_us=")
    skip = value("CHIBI_SKIP_SAMPLES:", 0)
    if not 0 <= 2*skip < len(pcm) or any(pcm[:2*skip]):
        raise ValueError("Playback skipped non-silent audio or has an invalid offset")
    onset, gaps = intervals(pcm[2*skip:])
    synth = value("CHIBI_SYNTH_MS:")
    duration = 1000 * len(pcm) / (2 * RATE)
    ratio = re.search(r"CHIBI_RTF:([0-9]+[.][0-9]+)", log)
    rtf = float(ratio[1]) if ratio else (synth / duration if synth is not None else None)
    turn = value("TURN_FIRST_QUEUE_MS:")
    if prefix is not None:
        boundary = 1000 * (prefix - skip) / RATE
        pause = next(((a, b) for a, b in gaps if a <= boundary <= b), None)
    else:
        # For the supplied fixture the first sentence break is the first
        # pause over 150 ms. Check boundaries by ear with other sentences.
        pause = next(((a, b) for a, b in gaps if b-a >= 150), None)
    extra = round(max(0, -(lead or 0))/1000)
    return dict(first_ms=first, turn_ms=turn, synth_ms=synth, audio_ms=duration, rtf=rtf,
                skipped_samples=skip, estimated_turn_voice_ms=turn+onset if turn is not None else None,
                voiced_ms=first+onset, boundary_ms=pause,
                estimated_gap_ms=pause[1]-pause[0]+extra if pause else None,
                min_lead_ms=value("CHIBI_MIN_LEAD_MS:"), extra_ms=extra,
                empty=log.count("SPEAKER:queue_empty"), frames=re.findall(r"CHIBI_FRAMES:(\d+)", log))


def run(port, command, out):
    port.write((command+"\n").encode())
    deadline = time.monotonic() + 30
    pcm = None
    lines = []
    while time.monotonic() < deadline:
        line = port.readline().decode("utf-8", "replace").strip()
        if not line:
            continue
        lines.append(line)
        if line.startswith(("ERROR:", "Guru ", "Backtrace:", "CHIBI:stopped", "abort()")):
            raise RuntimeError(line)
        if line.startswith("CHIBI_PCM:"):
            count = int(line.split(":")[1])
            if not 0 < count <= 2 * 380 * 256 * 2 or count % 2:
                raise ValueError("Unexpected PCM byte count")
            pcm = port.read(count)
            if len(pcm) != count:
                raise RuntimeError("Truncated USB PCM")
        if line == "CHIBI:done":
            break
    else:
        raise TimeoutError(command)
    if not pcm:
        raise RuntimeError("No PCM. Confirm chibi mode and the experiment firmware.")
    log = "\n".join(lines)+"\n"
    out.with_suffix(".log").write_text(log, encoding="utf-8")
    with wave.open(str(out.with_suffix(".wav")), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    report = analyze(log, pcm)
    print(out.name, json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    import serial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Use a positive repeat count")
    args.output.mkdir(parents=True, exist_ok=False)
    with serial.Serial(args.port, 115200, timeout=5, write_timeout=3) as device:
        time.sleep(2)
        device.reset_input_buffer()
        device.write(b"\nID\n")
        if b"CHIBI_KOHAKU" not in device.read_until(b"CHIBI_KOHAKU", 4096):
            raise RuntimeError("Expected K151 in chibi mode")
        for i in range(args.repeat):
            for mode in ("FULL", "PAIR"):
                stats = run(device, "TESTPACE"+mode, args.output / f"{mode.lower()}{i+1}")
                if stats["empty"] or stats["extra_ms"] or (stats["min_lead_ms"] or 0) < 150:
                    raise RuntimeError("Low playback margin. Inspect the saved log and PCM.")
                if not stats["boundary_ms"] or (mode == "PAIR" and len(stats["frames"]) != 2):
                    raise RuntimeError("Check sentence boundary and model response")
                time.sleep(.4)
