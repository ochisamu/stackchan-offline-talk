"""Score actual packed models with greedy native decoding. Each case runs in isolation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
from prepare import LAB, SOURCE, long_marks, probes


def clean(line):
    return re.sub("[。、！？\\s]", "", line)

def run(model, split, output, native):
    cases = [(r["group"], r["question"], r["answer"]) for r in probes() if r["split"] == split]
    if split == "dev":
        manifest = json.loads((SOURCE / "manifest.json").read_text())
        for i, line in enumerate((SOURCE / "dev.jsonl").read_text().splitlines()):
            row = json.loads(line)
            group = "legacy" if i < manifest["old_dev_rows"] else "extended"
            cases.append((group, row["question_kana"], row["answer_kana"]))
            cases.append((group + "_long", long_marks(row["question_kana"]), row["answer_kana"]))
    def generate(case):
        group, question, target = case
        proc = subprocess.run([str(native), str(model), question],
                              capture_output=True, text=True, timeout=40)
        answer = proc.stdout.strip()
        return dict(group=group, question=question, target=target, answer=answer,
                    exact=(proc.returncode == 0 and clean(target) == clean(answer)), completed=proc.returncode == 0)
    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(generate, cases))
    counts = Counter(r["group"] for r in results)
    exact = Counter(r["group"] for r in results if r["exact"])
    score = {k: [exact[k], n] for k, n in counts.items()}
    data = dict(model=str(model), sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                split=split, score=score, completed=sum(r["completed"] for r in results), cases=results)
    with output.open("x") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
    print(json.dumps(score), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("split", choices=["dev", "holdout"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path, default=LAB / ".cache/jmicro-current-native")
    args = parser.parse_args()
    run(args.model.resolve(), args.split, args.output, args.native.resolve())
