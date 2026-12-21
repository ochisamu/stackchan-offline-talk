"""Compare K151 synthesis with the accepted Kohaku PCM. Silent unless --play is given."""

import argparse
import hashlib
import time

import serial

CASES = {
    "mixed": {
        "CHIBIBENCH": "dce30788ff5b62fad9cd64b7054e848781909b3a77a9e003d87d79a47b75e663",
        "CHIBIBENCH こんにちは": "8b6604a2a02b4c686ad436483f83618d70564664488453e524fb722d2c6122fc",
    },
    "full": {
        "CHIBIBENCH": "c1f6a72884c3cf89877d1d185b7fc158e4492f07d6004811ab991cccf722563c",
        "CHIBIBENCH こんにちは": "dd3903230652c99cac7d7f32acd317b4d5cd95fa4d98ae6b2156df019d1017bc",
    },
    "block": {
        "CHIBIBENCH": "68247e19b090144db102c5865ab6f89fa16ac2674dc18faa02cdaf4ad4b98436",
        "CHIBIBENCH こんにちは": "358659c281cb8cd2e4a353066b79badd00a7e4c08b7464f605438bb7484bd6df",
    },
}


# Reference PCM from the previous K151 mixed kernel, before memory fusion.
# For these four cases, streaming on 60edca2 produced the same PCM as
# whole-utterance normalization. This is not true of arbitrary input.
EXTENDED = {
    "CHIBIBENCH ありがとお。うれしいな": "bd5721df294425b41c97fe12105194218dac49a2f4f55d22fede0c17d8522e01",
    "CHIBIBENCH すたっくちゃんだよ。よろしくね": "ab72dfadb16d923766657077ff4e80aa663e102bdc9d3e1f3a8934261661e157",
    "CHIBIBENCH きょおわなにしてあそぶ": "bedc3a13ea67eb3431ee0da7622e085bc3fe501702a84bed66248116a8b29a64",
    "CHIBIBENCH おつかれさま。すこしやすもおね": "66b0048f6f790fac2d4826906f6f0bac4351e31607171f2c3a0cde1a1122e23c",
}


# Long replies. The 309-frame case dates to 60edca2. All four hashes
# were verified on K151 with 1b511bd before extending tail streaming.
LONG_PLAYBACK = {
    "CHIBIWAV おつかれさま。すこしやすもおね。うん": "6d00a78df9ba91f086de1a396a0536ce7c7d81c7c823574867b18894ecfa39fc",
    "CHIBIWAV おつかれさま。すこしやすもおね。ありがとう": "a9bee24eb156a0fcd4d721454050d7a83666efced923c0c634cf146f35cbb770",
    "CHIBIWAV すたっくちゃんだよ。きょおわなにしてあそぼおか": "465e2184f215fe9533cbb0134839e54acc9b46b5a7bfa5228f1f022a9b137f78",
    "CHIBIWAV おつかれさま。すこしやすもおね。ありがとうね": "5ea02c6db88e6b8d01fe45cf425462affe68140b3a47832e62e99887cbd8f059",
}


def kernel(port, name=None):
    cmd = "CHIBIKERNEL" if name is None else "CHIBIKERNEL " + name
    port.write((cmd + "\n").encode())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        msg = port.readline().strip()
        if msg.startswith(b"ERROR:"):
            raise RuntimeError(msg)
        if msg.startswith(b"CHIBI_KERNEL:"):
            value = msg.split(b":", 1)[1].decode("ascii")
            if value not in CASES or (name is not None and name != value):
                raise ValueError(f"Unexpected kernel {value}")
            return value
    raise TimeoutError(cmd)


def run(port, cmd, expected, min_lead_ms=1):
    port.write((cmd + "\n").encode())
    deadline = time.monotonic() + 35
    elapsed = digest = first = lead = volume = rtf = None
    path = "unknown"
    while time.monotonic() < deadline:
        msg = port.readline().strip()
        # A panic resets the board before it can emit CHIBI:done. Report
        # the failing utterance and exception instead of a 35-second timeout.
        if msg.startswith((b"Guru Meditation Error:", b"Backtrace:", b"abort() was called", b"assert failed:")):
            raise RuntimeError(f"{cmd}: {msg.decode('utf-8', errors='replace')}")
        if msg.startswith((b"ERROR:", b"SPEAKER:queue_empty", b"CHIBI:stopped")):
            raise RuntimeError(msg)
        if msg in (b"CHIBI:acoustic_stream", b"CHIBI:acoustic"):
            path = msg.decode().split(":")[1]
        if msg.startswith(b"TEST_VOLUME:"):
            volume = int(msg.split(b":")[1])
            if not 0 <= volume <= 55:
                raise ValueError(f"Unexpected test speaker volume {volume}")
        if msg.startswith(b"CHIBI_FIRST_QUEUE_MS:"):
            first = int(msg.split(b":")[1])
        if msg.startswith(b"CHIBI_MIN_LEAD_MS:"):
            lead = int(msg.split(b":")[1])
        if msg.startswith(b"CHIBI_SYNTH_MS:"):
            elapsed = int(msg.split(b":")[1])
        if msg.startswith(b"CHIBI_RTF:"):
            rtf = float(msg.split(b":")[1])
        if msg.startswith(b"CHIBI_PCM:"):
            count = int(msg.split(b":")[1])
            if not 0 < count <= 380 * 512:
                raise ValueError(count)
            pcm = port.read(count)
            if len(pcm) != count:
                raise OSError("Short PCM transfer")
            digest = hashlib.sha256(pcm).hexdigest()
        if msg == b"CHIBI:done":
            if digest != expected or elapsed is None:
                raise ValueError(f"{cmd} unexpected output {digest}, time {elapsed}")
            if rtf is None:
                rtf = elapsed * 48 / count  # 24 kHz mono PCM16, elapsed in ms
            if cmd.startswith("CHIBIWAV"):
                if first is None or first >= elapsed or lead is None or lead < min_lead_ms:
                    raise ValueError(f"{cmd} timing check failed: {first=} {elapsed=} {lead=} {min_lead_ms=}")
                # Older firmwares do not report the mixer setting.
                level = volume if volume is not None else "unknown"
                return f"{path}, volume {level}, queue {first} ms, min lead {lead} ms, total {elapsed} ms, RTF {rtf:.4f}"
            return f"{elapsed} ms, RTF {rtf:.4f}"
    raise TimeoutError(cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--play", action="store_true", help="Play on the device and check streaming")
    parser.add_argument("--kernel", choices=(*CASES, "all"), help="Temporarily change the active kernel")
    parser.add_argument("--extended", action="store_true", help="Check additional mixed-kernel replies")
    parser.add_argument("--min-lead-ms", type=int,
                        help="Require this many milliseconds of estimated audio left at each refill")
    args = parser.parse_args()
    if args.min_lead_ms is not None and (not args.play or args.min_lead_ms < 1):
        parser.error("--min-lead-ms requires --play and a positive integer")
    if args.extended and args.kernel not in (None, "mixed"):
        parser.error("--extended requires mixed-kernel synthesis")
    if args.extended:
        args.kernel = "mixed"
    if args.repeat < 1:
        parser.error("repeat must be positive")
    with serial.Serial(args.port, 115200, timeout=3) as port:
        time.sleep(2)
        port.reset_input_buffer()
        port.write(b"\nID\n")
        if b"CHIBI_KOHAKU" not in port.read_until(b"CHIBI_KOHAKU", 4096):
            raise RuntimeError("Expected a K151 running the Kohaku chibi firmware")
        original = kernel(port)
        modes = list(CASES) if args.kernel == "all" else [args.kernel or original]
        try:
            for mode in modes:
                kernel(port, mode)
                cases = CASES[mode] | EXTENDED if args.extended else CASES[mode]
                if args.extended and args.play:
                    cases = cases | LONG_PLAYBACK
                for i in range(args.repeat):
                    for cmd, expected in cases.items():
                        if args.play:
                            cmd = cmd.replace("CHIBIBENCH", "CHIBIWAV")
                        elapsed = run(port, cmd, expected, args.min_lead_ms or 1)
                        print(mode, i + 1, cmd, elapsed, "PCM OK", flush=True)
        finally:
            kernel(port, original)


if __name__ == "__main__":
    main()
