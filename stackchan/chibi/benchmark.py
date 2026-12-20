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


def run(port, cmd, expected):
    port.write((cmd + "\n").encode())
    deadline = time.monotonic() + 35
    elapsed = digest = first = lead = None
    while time.monotonic() < deadline:
        msg = port.readline().strip()
        if msg.startswith((b"ERROR:", b"SPEAKER:queue_empty", b"CHIBI:stopped")):
            raise RuntimeError(msg)
        if msg.startswith(b"CHIBI_FIRST_QUEUE_MS:"):
            first = int(msg.split(b":")[1])
        if msg.startswith(b"CHIBI_MIN_LEAD_MS:"):
            lead = int(msg.split(b":")[1])
        if msg.startswith(b"CHIBI_SYNTH_MS:"):
            elapsed = int(msg.split(b":")[1])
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
            if cmd.startswith("CHIBIWAV"):
                if first is None or first >= elapsed or lead is None or lead <= 0:
                    raise ValueError(f"{cmd} timing check failed: {first=} {elapsed=} {lead=}")
                return f"queue {first} ms, min lead {lead} ms, total {elapsed}"
            return elapsed
    raise TimeoutError(cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--play", action="store_true", help="Play on the device and check streaming")
    parser.add_argument("--kernel", choices=(*CASES, "all"), help="Temporarily change the active kernel")
    args = parser.parse_args()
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
                for i in range(args.repeat):
                    for cmd, expected in CASES[mode].items():
                        if args.play:
                            cmd = cmd.replace("CHIBIBENCH", "CHIBIWAV")
                        elapsed = run(port, cmd, expected)
                        print(mode, i + 1, cmd, elapsed, "ms, PCM OK", flush=True)
        finally:
            kernel(port, original)


if __name__ == "__main__":
    main()
