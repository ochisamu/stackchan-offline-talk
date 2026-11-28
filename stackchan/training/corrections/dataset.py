"""Paired counterfactual prompts with a rejected name and a held-out wording split."""

import argparse
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare import LAB, SOURCE, OUTPUT as V4, key, probes

OUT = LAB / ".cache/stackchan-slm-v5"
BASE = V4 / "c5-2100-1"


def tsv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def case_rows(split):
    rows = []
    for i, r in enumerate(tsv(HERE / "pairs.tsv")):
        if r["split"] != split:
            continue
        for target, foil, form in (("a", "b", "first"), ("b", "a", "second")):
            rows.append((str(i), r[form].format(**r), r[target] + "だね", r[foil] + "だね"))
    if split == "test":
        rows += [("everyday", r["question"], r["answer"], "") for r in tsv(HERE / "everyday_test.tsv")]
    return rows


def build(variety=False, dropout=0.0):
    dest = OUT / ("pairs-subword.npz" if dropout else "pairs-varied.npz" if variety else "pairs.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    rng = random.Random(422)
    tok = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    blocked_names = {r[k] for r in tsv(HERE / "pairs.tsv") for k in ("a", "b")}
    blocked_names.update(r["answer"][:-2] for r in probes() if r["group"] in ("correction", "name"))
    excluded = {key(q) for split in ("dev", "test") for _, q, _, _ in case_rows(split)}
    excluded.update(key(r["question"]) for r in probes())
    forms = [
        line.split("\t")
        for line in (HERE / "clauses.tsv").read_text().splitlines()
        if not line.startswith("#")
    ]
    initial = list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわ")
    final = list("あいかきこさしずせたとなねのはほまみむめもやゆよりるん")
    if variety:
        initial += list("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ")
        final += list("がぎぐげござじずぜぞだづでどばびぶべぼぱぴぷぺぽーつくぐふ")
    names = set(
        "こたろう すずね はるき ななこ あおと りょうすけ えいじ しんじ しょうた ひろみ れんげ そらね ひろのぶ ゆかり りょうこ こうすけ つぐみ まりえ はるな まなみ".split()
    )
    for _ in range(18000):
        names.add(rng.choice(initial) + "".join(rng.choices(final, k=rng.choice([1, 2, 2, 2, 3]))))
    names = sorted(names - blocked_names)
    xs, ys, decision, rejected = [], [], [], []
    joins = ["。", "。", "。", "、", "よ。", "からね。", "んだ。", "けど", ""]
    pre = ["", "", "", "ねえ。", "あのね", "きいて。", "それでね。", "じつは", "なまえのことだけど"]
    end = [
        "",
        "",
        "。",
        "だよ",
        "ね",
        "。わたしのなまえは",
        "。よんでみて",
        "。なんてよぶ",
        "。なまえでよんで",
        "。だからね",
    ]
    ranks = {
        tuple(pair): i
        for i, pair in enumerate(json.loads((SOURCE / "tokenizer.json").read_text())["model"]["merges"])
    }
    segment_rng = random.Random(162)

    def encode_prompt(q):
        if not dropout or segment_rng.random() >= 0.5:
            return tok.encode(q).ids
        # At each merge, skip individual available merges stochastically, then
        # apply the remaining best rank. Punctuation is isolated by this vocabulary.
        parts = list(q)
        while True:
            choices = [
                (ranks[pair], i)
                for i, pair in enumerate(zip(parts, parts[1:]))
                if pair in ranks and segment_rng.random() >= dropout
            ]
            if not choices:
                return [tok.token_to_id(t) for t in parts]
            best = min(rank for rank, _ in choices)
            positions = {i for rank, i in choices if rank == best}
            merged = []
            i = 0
            while i < len(parts):
                if i in positions:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged

    def add(q, right, wrong):
        assert key(q) not in excluded
        prompt = [1] + encode_prompt(q) + [2]
        ans = tok.encode(right + "だね").ids + [3]
        bad = tok.encode(wrong + "だね").ids + [3]
        first = next(i for i, (a, b) in enumerate(zip(ans, bad)) if a != b)
        seq = prompt + ans
        assert len(seq) <= 72 and 4 not in seq
        xs.append(seq[:-1] + [0] * (72 - len(seq)))
        ys.append([-100] * (len(prompt) - 1) + ans + [-100] * (72 - len(seq)))
        decision.append(len(prompt) - 1 + first)
        rejected.append(bad[first])

    if variety:
        stems = [
            "ほんとのよびなは{}",
            "わたしは{}だよ",
            "{}ってへんじして",
            "いつも{}でとおしてる",
            "{}にしてくれたらうれしいな",
            "きょうからは{}なんだ",
            "{}はぼくのこと",
            "わたしのよびかたは{}",
            "{}がしたのなまえ",
        ]
        foils = [
            "{}ってよくまちがわれる",
            "わたしは{}ではない",
            "{}っていうのをていせいして",
            "それは{}とまちがってるよ",
            "{}はもうやめたんだ",
            "なまえを{}といいまちがえた",
            "まえはいったん{}といった",
            "{}なのはあのこ",
            "{}のほうはみょうじ",
            "よぶときに{}はだめ",
        ]
        # The position of a clause must not determine its label.
        forms += list(zip(stems, foils[: len(stems)]))
        pre += [
            "ちょっといいかな。",
            "こんなことがあったんだ。",
            "もういちどいうね。",
            "ぼくね、",
            "ええと、",
            "あなたにはなすね。",
        ]
        end += [
            "。わかったかな",
            "。どっちだった",
            "。じぶんのほうをいって",
            "。なまえはどっち",
            "。じゃあよんでみてほしい",
        ]
    for _ in range(64000 if variety else 36000):
        a, b = rng.sample(names, 2)
        if rng.random() < 0.22 and len(a) >= 3:
            j = rng.randrange(len(a))
            close = a[:j] + rng.choice(final) + a[j + 1 :]
            if close != a and close not in blocked_names:
                b = close
        left = rng.choice(forms)
        right = left if rng.random() < 0.55 else rng.choice(forms)
        prefix, join, suffix = rng.choice(pre), rng.choice(joins), rng.choice(end)
        add(prefix + left[0].format(a) + join + right[1].format(b) + suffix, a, b)
        add(prefix + left[1].format(a) + join + right[0].format(b) + suffix, b, a)
    np.savez(
        dest,
        x=np.array(xs, dtype=np.int16),
        y=np.array(ys, dtype=np.int16),
        position=np.array(decision, dtype=np.int16),
        foil=np.array(rejected, dtype=np.int16),
    )
    print(f"{len(xs)} utterances generated in pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variety", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    args = parser.parse_args()
    build(args.variety, args.dropout)
