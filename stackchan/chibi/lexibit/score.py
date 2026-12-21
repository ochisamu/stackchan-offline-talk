"""Summarize K151 TESTPACE logs. Supply one complete turn per file."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean, median

RATE = 24000


def score(log):
    if "CHIBI:done" not in log or any(s in log for s in (
            "ERROR:", "SPEAKER:queue_empty", "CHIBI:stopped", "Guru Meditation", "Backtrace:")):
        raise ValueError("Incomplete turn or playback failure")

    def field(key):
        values = re.findall(r"^" + key + r":(.+)$", log, re.M)
        if len(values) != 1:
            raise ValueError(f"Expected exactly one {key} per log")
        return values[0].strip()

    meta = field("CHIBI_PSRAM")
    samples = int(meta.split("samples=")[1])
    synth = int(field("CHIBI_SYNTH_MS"))
    # Legacy firmware reports elapsed time rounded down to whole ms.
    ratio = synth * RATE / (1000 * samples)
    if "CHIBI_RTF:" in log:
        rtf = float(field("CHIBI_RTF"))
        if not ratio - .000051 <= rtf <= ratio + RATE / (1000*samples) + .000051:
            raise ValueError("RTF inconsistent with time and PCM length")
    else:
        rtf = ratio
    return dict(asr_ms=int(field("TURN_ASR_READY_MS")),
                reply_ms=int(field("REPLY_MS")),
                caption_ms=int(field("TURN_CAPTION_MS")),
                queue_ms=int(field("TURN_FIRST_QUEUE_MS")),
                synth_ms=synth, audio_ms=1000*samples/RATE, rtf=rtf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    scores = [score(p.read_text(encoding="utf-8")) for p in args.logs]
    result = {"runs": len(scores), "under_1s": sum(s["queue_ms"] < 1000 for s in scores)}
    for key in scores[0]:
        data = [s[key] for s in scores]
        result[key] = {op.__name__: round(op(data), 5) for op in (min, median, mean, max)}
    print(json.dumps(result, indent=2))
