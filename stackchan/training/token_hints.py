"""Build short speculative decoding hints from the dialogue model's own transitions."""
import argparse
from collections import Counter, defaultdict
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
V5 = "ff6c4c0c39f943d1fbd782f4acc329ae38ee9f558a1975768ba014af38f9aed7"


ADAPTED = "b15cbbface8ad2c1c2ccd78e4f73f0a1a2fecfde9ea124782a7e68e48d5eb664"


FOLLOW = "08d5dcff99db63b135715cca5e77a0593e0b28f1ec99910872a036e0b3841519"


CONTRAST = "2ed7b50c8352531c467750d72a1fde28d5cbbdfaa697263ae2c2710be4562142"


STORIES = "85d97cf927c09278daa17562c2e28710dba10d771b54e60a0d529d81f7e40be2"


LISTENING = "15e0e2d0733a99fecaee979a70e18d2757801339c728651e9bab911b451180a8"
ENDINGS = "bb6aa5680a9b35026b68f601449b2339527ca69ba3f225fdb25d16952c495619"


REQUESTS = "38e334e6c2f868812f37035156ccb68729c72a7955aadea813ff4b686950c260"


def counts(model, tokenizer=None, features=None):
    data = model.read_bytes()
    adaptive = data.startswith((b'KLMW8v4\0', b'KLMW8v5\0'))
    loop = adaptive or data.startswith(b'KLMW8v3\0')
    if tokenizer is not None:
        digest = hashlib.sha256(data).hexdigest()
        # The recurrent decoder validates its own header and checksum when opened.
        if not loop and digest not in (ADAPTED, FOLLOW, CONTRAST, STORIES, LISTENING, ENDINGS, REQUESTS):
            raise ValueError("Unexpected adapted model")
        import random
        from tokenizers import Tokenizer
        from conversation.adapt import examples
        tok = Tokenizer.from_file(str(tokenizer))
        rng = random.Random(2412)
        # Only prompt IDs. The model generates each continuation itself.
        extra = [tuple(tok.encode(q).ids) for group in examples().values()
                 for q, _ in rng.sample(group, min(20, len(group)))]
        if loop or digest in (FOLLOW, CONTRAST, STORIES, LISTENING, ENDINGS, REQUESTS):
            for topic, rows in examples(follow=True, broad=True).items():
                # Broaden coverage of short conversational replies. Only
                # generated token histories are retained, never the prompt.
                n = min(256 if topic == "play" else 28, len(rows))
                extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(rows, n))
        if loop or digest in (CONTRAST, STORIES, LISTENING, ENDINGS, REQUESTS):
            from conversation.adapt import contrasts
            for rows in contrasts().values():
                extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(rows, min(42, len(rows))))
            # Sample more everyday conversation where several replies share
            # the first token. The draft still sees output tokens only.
            for topic, rows in [*examples().items(), *examples(2, True, True).items()]:
                if topic in ('doing', 'date', 'againplay'):
                    extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(rows, min(160, len(rows))))
        if loop or digest in (STORIES, LISTENING, ENDINGS, REQUESTS):
            for rows in contrasts(stories=True).values():
                extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(rows, min(25, len(rows))))
            # Returning from a trip and returning home share a common prefix.
            rows = examples()["back"]
            extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(rows, min(160, len(rows))))
        if loop or digest in (LISTENING, ENDINGS, REQUESTS):
            for rows in contrasts(stories=True, listening=True).values():
                extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(rows, min(16, len(rows))))
        if loop or digest == REQUESTS:
            for new in (False, True):
                for rows in contrasts(True, True, 'all', requests=new).values():
                    extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(rows, min(32, len(rows))))
        if loop:
            from conversation9.loop import rows as training_rows
            prompts = list(training_rows(random.Random(445)))
            extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(prompts, 400))
            extra.extend(tuple(tok.encode(prefix + greeting).ids)
                         for prefix in ('', 'ねえ', 'あのね', 'すたっくちゃん')
                         for greeting in ('こんばんわ', 'こんばんは'))
        if adaptive:
            from conversation10.follow import examples as revised_rows
            prompts = list(revised_rows(random.Random(451)))
            extra.extend(tuple(tok.encode(q).ids) for q, _ in rng.sample(prompts, 640))
    else:
        extra = []
    if tokenizer is None and hashlib.sha256(data).hexdigest() != V5:
        raise ValueError("Expected StackChan dialogue model v5")
    freq = defaultdict(Counter)
    training_prompts = set(extra) if loop or hashlib.sha256(data).hexdigest() in (FOLLOW, CONTRAST, STORIES, LISTENING, ENDINGS, REQUESTS) else set()
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "klm.so"
        subprocess.run(["cc", "-std=c11", "-O3", "-march=native", "-ffp-contract=off", "-fPIC", "-shared",
                        "-DKLM_BPE=1", "-DKLM_DIM=256", "-DKLM_HEADS=8", "-DKLM_FF=768",
                        str(ROOT / "tiny_lm/klm.c"), "-lm", "-o", str(lib)], check=True)
        lm = ct.CDLL(str(lib))
        lm.klm_open.argtypes = [ct.c_void_p, ct.c_size_t]
        lm.klm_open.restype = ct.c_void_p
        lm.klm_reset.argtypes = lm.klm_close.argtypes = [ct.c_void_p]
        lm.klm_reset.restype = lm.klm_close.restype = None
        lm.klm_step.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p]
        if features is not None:
            lm.klm_draft_state.argtypes = [ct.c_void_p]
            lm.klm_draft_state.restype = ct.c_void_p
        buf = ct.create_string_buffer(len(data) + 15)
        addr = (ct.addressof(buf) + 15) & ~15
        ct.memmove(addr, data, len(data))
        m = lm.klm_open(addr, len(data))
        if not m:
            raise RuntimeError("klm_open failed")
        try:
            # Deterministic one- and two-token prompts. No test queries,
            # recorded interactions, speech data or reply strings are used.
            singles = [(i,) for i in range(5, 1024)]
            pairs = [(i, 5 + (389*i + 167*k) % 1019)
                     for k in range(1, 7) for i in range(5, 1024)]
            for prompt in singles + pairs + extra:
                # Give natural prompts more influence than arbitrary token pairs.
                weight = 10 if prompt in training_prompts else 1
                lm.klm_reset(m)
                for token in (1, *prompt, 2):
                    y = lm.klm_step(m, token, None)
                    if y < 0:
                        raise RuntimeError("Invalid prompt")
                if features is not None:
                    state = ct.string_at(lm.klm_draft_state(m), 256)
                history = [2]
                x = 2
                for _ in range(31):
                    if y == 3:
                        break
                    z = lm.klm_step(m, y, None)
                    if z < 0:
                        raise RuntimeError("Generation failed")
                    history.append(y)
                    if features is not None and len(history) <= 6:
                        features.append((tuple(history[1:]), z, state, weight))
                    for width in range(3, min(5, len(history)) + 1):
                        freq[tuple(history[-width:])][z] += weight
                    freq[x, y][z] += weight
                    freq[y][z] += weight
                    x, y = y, z
        finally:
            lm.klm_close(m)
    return freq


def header(freq, compact=False):
    def best(counter):
        token, n = counter.most_common(1)[0]
        return (0 if token == 3 else token) if 2*n >= sum(counter.values()) else None

    single = {k: best(v) or 0 for k, v in freq.items() if isinstance(k, int)}
    out = ["// Generated by training/token_hints.py from StackChan v5 (ikai), CC BY-SA 4.0.",
           "// See stackchan/training/SLM-LICENSE.md for attribution and source.",
           "#pragma once", "#include <stdint.h>", "static const uint16_t token_hints[1024] = {"]
    for k, v in sorted(single.items()):
        if v:
            out.append(f"    [{k}] = {v},")
    out.extend(["};", "static const uint64_t suffix_hints[] = {"])
    # No zero token in generated text. Each suffix uses up to five 10-bit IDs.
    # Store only exceptions to the shorter suffix's prediction.
    selected = {}
    for key in sorted((k for k in freq if isinstance(k, tuple)), key=len):
        best, _ = freq[key].most_common(1)[0]
        if compact and len(key) == 2 and (0 if best == 3 else best) == single[key[-1]]:
            continue
        if len(key) > 2 and best == freq[key[1:]].most_common(1)[0][0]:
            continue
        value = 0
        for token in key:
            value = (value << 10) | token
        selected[value] = 0 if best == 3 else best
    for context, token in sorted(selected.items()):
        out.append(f"    0x{(context << 10) | token:015x}ULL,")
    return "\n".join(out + ["};", ""])


def contextual_header(features, width=128, budget=96):
    """Small linear next-token predictors for ambiguous initial prefixes.

    Each row scores one speculative token using the SEP projection input.
    Train only from native generations, without any reference answers.
    """
    import numpy as np
    by_prefix = defaultdict(list)
    for prefix, token, state, weight in features:
        by_prefix[prefix].append((token, state, weight))
    groups = []
    for prefix, rows in by_prefix.items():
        counts = Counter()
        for token, _, weight in rows:
            counts[token] += weight
        labels = [z for z, count in counts.most_common(12) if count >= 4]
        if len(labels) > 1:
            # Prioritize prefixes where a constant hint misses most often.
            priority = sum(counts[z] for z in labels[1:]) / len(labels)
            groups.append((priority, prefix, labels))
    out = ['// Linear proposals for the first batch only. No token bypasses verification.',
           '#define KLM_CONTEXT_HINTS 1',
           'enum { draft_width = %d };' % width,
           'static const struct { uint64_t key_token; int8_t w[draft_width]; } draft_heads[] = {']
    for _, prefix, labels in sorted(groups, reverse=True):
        if len(labels) > budget:
            continue
        budget -= len(labels)
        rows = by_prefix[prefix]
        x = np.stack([np.frombuffer(s, np.int8)[:width] for _,s,_ in rows]).astype(np.float64)
        x /= np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True))
        y = np.asarray([z for z,_,_ in rows])[:,None] == np.asarray(labels)
        weights = np.asarray([w for _,_,w in rows])[:,None]
        w = np.linalg.solve(x.T @ (x * weights) + np.eye(width)*2, x.T @ (y * weights))
        q = np.rint(127*w / max(1.e-8, np.abs(w).max())).astype(np.int8)
        key = 0
        for z in prefix:
            key = (key << 10) | z
        for z, row in zip(labels, q.T):
            word = (key << 10) | (0 if z == 3 else z)
            out.append('    {0x%015xULL, {%s}},' % (word, ','.join(map(str, row))))
    return '\n'.join(out + ['};', ''])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="v5 tokenizer for the adapted model")
    args = parser.parse_args()
    data = args.model.read_bytes()
    loop = data.startswith((b"KLMW8v3\0", b"KLMW8v4\0", b"KLMW8v5\0"))
    features = [] if loop else None
    output = header(counts(args.model, args.tokenizer, features),
                    compact=loop or hashlib.sha256(data).hexdigest() == REQUESTS)
    if features:
        output += contextual_header(features)
    if args.tokenizer:
        output = output.replace("StackChan v5", "StackChan v5 adapted")
    print(output, end="")
