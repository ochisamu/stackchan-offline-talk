"""Use the firmware's greedy C decoder. Score a role swap only when both answers match."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
from pathlib import Path
from dataset import LAB, V4, case_rows
import sys

sys.path.append(str(LAB))
from stackchan.training.evaluate import clean


def score(model, split, dest):
    def predict(row):
        group, q, target, foil = row
        run = subprocess.run(
            [V4 / "klm-native", model, q], capture_output=True, text=True, timeout=30, check=True
        )
        answer = run.stdout.strip()
        return dict(
            pair=group,
            question=q,
            target=target,
            answer=answer,
            exact=clean(answer) == clean(target),
            foil=bool(foil) and clean(answer) == clean(foil),
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(predict, case_rows(split)))
    names = [r for r in rows if r["pair"] != "everyday"]
    pairs = Counter(r["pair"] for r in names if r["exact"])
    daily = [r for r in rows if r["pair"] == "everyday"]
    counts = dict(
        correct=sum(r["exact"] for r in names),
        total=len(names),
        both=sum(n == 2 for n in pairs.values()),
        pairs=len(names) // 2,
        foil=sum(r["foil"] for r in names),
        daily=sum(r["exact"] for r in daily),
        daily_total=len(daily),
    )
    with dest.open("x") as out:
        json.dump(
            dict(sha256=hashlib.sha256(model.read_bytes()).hexdigest(), scores=counts, rows=rows),
            out,
            ensure_ascii=False,
            indent=2,
        )
    print(f"{model.parent.name} {counts}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    score(a.model.resolve(), a.split, a.output)
