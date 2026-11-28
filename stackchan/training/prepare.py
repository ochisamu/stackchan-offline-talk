"""Build repeatable adaptation batches from v3 training rows and new kana utterances."""
import argparse
import csv
import json
from pathlib import Path
import random
import re
import shutil
import sys

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "tiny_lm"))
from prepare_bpe import dialogue_row
from robust_data import long_marks

SOURCE = LAB / ".cache/slm-v3-data-c"
OUTPUT = LAB / ".cache/stackchan-slm-v4"

# Use the v3 answers to keep its voice and kana pronunciation.
POLAR = [
    ("さむくない さむくはない さむくわない さむくなかった さむさをかんじない さむくなんてない", "さむくわないんだね"),
    ("さむい さむくなった さむくてこまる さむかった ひえてさむい", "さむいね。あたたかくしてね"),
    ("あつくない あつくはない あつくわない あつくなかった あつさをかんじない あつくなんてない", "あつくわないんだね"),
    ("あつい あつくなった あつくてこまる あつかった むしあつい", "あついね。みずおのんで。すこしやすもお"),
    ("ねむくない ねむたくない ねむくはない ねむたくわない ねむけはない ねむくなかった", "まだねむくないんだね"),
    ("ねむい ねむたくなった ねむたかった ねむくなった ねむたい", "ねむいんだね。すこしやすもお"),
    ("つかれていない つかれてない つかれなかった つかれてはいない つかれてわない つかれをかんじない", "げんきなんだね。なにおしよおか"),
    ("つかれてる つかれた つかれている つかれちゃった くたくたになった", "おつかれさま。すこしやすもおね"),
    ("おなかすいてない おなかがすいていない おなかはすかない おなかがへってない おなかすかなかった", "いまわおなかがあいていないんだね"),
    ("おなかすいた おなかがすいた おなかがすいてる おなかへった おなかがへってきた", "おなかがすいたんだね。ごはんにしよお"),
]
PREFIX = "|ねえ|あのね|ぼくは|わたしわ|さっきから|じつはいま|きょーは|きょおわ|いまは|ほんとうに|きいて。|まだ|なんだか|いまのところ|きょうのわたしは".split("|")
SUFFIX = "|よ|ね|んだ|の|んだよ|んだよね|なあ|みたい|かも|です|っておもった|きがする|のよ|んだけどね".split("|")
NAME = ["わたしのなまえは{}だよ", "ぼくわ{}っていうんだ", "{}ってよんで", "なまえは{}。いってみて", "わたしは{}。なまえわなに", "{}がぼくのなまえだよ", "わたしのことを{}とよんでね", "ぼくのよびかたは{}だよ", "{}ってなまえなんだ。よんでくれる", "なまえをいってみるね。{}だよ", "はじめまして。ぼくは{}です", "{}ってよんでくれたらうれしいな"]
# In every template x is right and y is the distractor, in both word orders.
CORRECT = ["{y}じゃなくて{x}だよ", "{y}でわなく{x}だよ", "{y}じゃない。{x}ってよんで", "{y}とまちがえたね。ぼくは{x}", "{y}はまちがいで{x}がただしいよ", "{y}といったけど{x}にしてね", "{x}だよ。{y}じゃないよ", "{x}ってよんで。{y}とちがうよ", "ぼくは{x}。{y}とまちがえないで", "ほんとのなまえは{x}。{y}ではないんだ", "ただしいのは{x}で{y}はちがうよ", "{x}なのに{y}ってよばれちゃった"]

def key(q):
    return re.sub(r"[。、！？\s]", "", long_marks(q)).replace("は", "わ").replace("を", "お")

def probes():
    with (HERE / "probes.tsv").open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))

def prepare(cycle):
    dest = OUTPUT / f"data-{cycle}"
    dest.mkdir(parents=True, exist_ok=False)
    rng = random.Random(16300 + cycle)
    tok = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    shutil.copyfile(SOURCE / "tokenizer.json", dest / "tokenizer.json")
    tests = [r for r in probes() if cycle >= 4 or r["group"] != "device"]
    dev = [json.loads(line) for line in (SOURCE / "dev.jsonl").read_text().splitlines()]
    excluded = {key(r["question"]) for r in tests} | {key(r["question_kana"]) for r in dev}
    reserved_names = {r["answer"][:-2] for r in tests if r["group"] in ("name", "correction")}
    original = []
    everyday = []
    group_answers = {}
    device_rows = [line.split("\t") for line in (HERE / "device.tsv").read_text().splitlines()] if cycle >= 4 else []
    device_answers = {group: answer for group, answer, _ in device_rows}
    device_replay = set()
    with (SOURCE / "train.jsonl").open() as stream:
        for i, line in enumerate(stream):
            r = json.loads(line)
            group_answers[r["group"]] = r["answer_kana"]
            q = r["question_kana"]
            if key(q) not in excluded and not (("name" in r["group"] or "copy" in r["group"]) and any(n in q for n in reserved_names)):
                if r["group"] in device_answers:
                    device_replay.add((q, device_answers[r["group"]]))
                    continue
                original.append(i)
                if not r["group"].startswith("v3_"):
                    everyday.append((q, r["answer_kana"]))
    replay = rng.sample(original, 42000)
    onsets = "あ い う え お か き こ さ し す せ た ち つ と な に の は ひ ふ ほ ま み む め も や ゆ よ ら り る れ わ".split()
    ends = "あ い う え お か き こ さ し す せ た と な の は ひ ほ ま み む め も や ゆ よ ら り る れ ん".split()
    names = set("はる みく ゆい みお りく さくら かえで ひかる とうま あかり かなた まひろ いおり はると ひまり あやめ かずき ちあき みなみ ひなた りょうた さやか まなと".split())
    for _ in range(12000):
        names.add(rng.choice(onsets) + (rng.choice(ends[:-1]) if rng.random() < .7 else "") + rng.choice(ends))
    names = sorted(names - reserved_names)
    samples = []
    def add(q, a):
        if key(q) not in excluded:
            samples.append(dialogue_row(tok, q, a))
    for forms, answer in POLAR:
        for _ in range(850):
            add(rng.choice(PREFIX) + rng.choice(forms.split()) + rng.choice(SUFFIX), answer)
    for _ in range(18000):
        x, y = rng.sample(names, 2)
        q = rng.choice(NAME).format(x) if rng.random() < .40 else rng.choice(CORRECT).format(x=x, y=y)
        add(rng.choice(["", "", "ねえ。", "あのね。"]) + q, x + "だね")
    if cycle >= 3:
        for line in (HERE / "everyday.tsv").read_text().splitlines():
            group, variations = line.split("\t")
            for q in variations.split("|"):
                for prefix in ("", "ねえ", "あのね。", "きいてよ。", "そういえば", "わたしね。"):
                    for suffix in ("", "。", "ってはなし", "なんだけどね"):
                        add(prefix + q + suffix, group_answers[group])
        vocab = ["まひろ", "せいら", "はるか", "あきこ", "さほ", "さとし", "まこと", "たくま", "みすず", "ひろと", "ゆめか", "ふうこ", "なぎさ", "ゆうき", "めぐみ"]
        # Train on several positions of both the call-name and the foil.
        for _ in range(16000):
            x, y = rng.sample(names if rng.random() < .7 else vocab, 2)
            form = rng.choice(CORRECT + ["{x}とよんでほしいな。{y}はべつのひと", "なまえをいえば{x}。{y}ではないからね", "{y}だとおもったかな。ほんとは{x}だよ", "{y}ってよばないで。ほんみょうは{x}", "{x}がじぶんのなまえだよ。{y}とまちがわれるんだ"])
            add(rng.choice(["", "じつは", "あのね。", "きいて。"]) + form.format(x=x, y=y), x + "だね")
    for q, a in sorted(device_replay):
        add(q, a)
    for _, a, forms in device_rows:
        for q in forms.split("|"):
            for prefix in ("", "ねえ", "ねえ。", "すたっくちゃん。", "あのね", "おしえて。", "ところで", "それで", "じゃあ"):
                for suffix in ("", "。", "かな", "おしえてね", "ってききたいんだ"):
                    add(prefix + q + suffix, a)
    teacher_offset = len(replay) + len(samples)
    if cycle >= 2:
        # Keep v3's decision boundaries on varied readings, including noisy ASR inputs.
        # The teacher sees the same perturbed questions as the student.
        for _ in range(30000):
            q, a = rng.choice(everyday)
            q = q.split("。はなしをきいてくれる")[0].removeprefix("そういえば。").removeprefix("ねえ。").removeprefix("あのね。").rstrip("。")
            if len(q) > 5 and rng.random() < .55:
                cut = rng.randrange(len(q))
                q = q[:cut] + q[cut + rng.choice([1, 2]):]
            if rng.random() < .4:
                q = long_marks(q)
            q = rng.choice(["", "", "あの", "わたしね", "きょうね", "それとね", "ぼくは"]) + q
            q += rng.choice(["", "", "かな", "んだけど", "のさ", "んだよね"])
            add(q, a)
    # Samples before this offset have supervised labels. The tail uses the frozen v3 teacher.
    # All generated names have separate positive and reversed correction examples.
    rows, labels = zip(*samples)
    for file, extra in (("dialogue", rows), ("labels", labels)):
        base = np.load(SOURCE / f"{file}-train.npy")[replay]
        np.save(dest / f"{file}-train.npy", np.concatenate([base, np.asarray(extra, dtype=base.dtype)]))
    (dest / "mix.json").write_text(json.dumps(dict(replay=len(replay), teacher_offset=teacher_offset)))
    check = [(r["question_kana"], r["answer_kana"]) for r in dev]
    check.extend((r["question"], r["answer"]) for r in tests if r["split"] == "dev")
    xs, ys = zip(*(dialogue_row(tok, q, a) for q, a in check))
    np.save(dest / "dialogue-dev.npy", np.asarray(xs, dtype=np.uint16))
    np.save(dest / "labels-dev.npy", np.asarray(ys, dtype=np.int16))
    print(f"cycle={cycle} replay={len(replay)} new={len(samples)} dev={len(check)}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cycle", type=int, choices=[1, 2, 3, 4])
    prepare(parser.parse_args().cycle)
