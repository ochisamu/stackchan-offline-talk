"""Evaluate W8A8 generation; dev exact match is not broad conversation accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from robust_data import long_marks

def clean(text):return re.sub("[。、！？]","",text)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,nargs="+",required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.data/"manifest.json").read_text())
    dev=[json.loads(s) for s in (args.data/"dev.jsonl").read_text().splitlines()]
    for model in args.models:
        checksum=hashlib.sha256(model.read_bytes()).hexdigest()
        dest=args.out/f"{model.stem}-{checksum[:8]}.json"
        if dest.exists():raise FileExistsError(dest)
        cases=[]
        for i,row in enumerate(dev):
            for variant in ("canonical","long_marks"):
                question=row["question_kana"] if variant=="canonical" else long_marks(row["question_kana"])
                run=subprocess.run([str(args.native.resolve()),str(model.resolve()),question],
                    capture_output=True,text=True,timeout=15)
                prediction=run.stdout.strip()
                cases.append(dict(group=row["group"],question=row["question"],
                    question_kana=question,answer_kana=row["answer_kana"],prediction=prediction,
                    split="old" if i<manifest["old_dev_rows"] else "new",variant=variant,
                    exact=run.returncode==0 and clean(prediction)==clean(row["answer_kana"]),
                    terminated=run.returncode==0))
        summary={}
        for split in ("old","new"):
            for variant in ("canonical","long_marks"):
                rows=[r for r in cases if r["split"]==split and r["variant"]==variant]
                summary[f"{split}_{variant}"]=dict(total=len(rows),exact=sum(r["exact"] for r in rows),
                    terminated=sum(r["terminated"] for r in rows))
        report=dict(model_sha256=checksum,model_bytes=model.stat().st_size,
            runtime="Native C W8A8, same decoder as RLCD",summary=summary,cases=cases,
            warning="Known families/answers; dev used for selection. Exact match is not semantic dialogue accuracy. Long-mark conditions include unchanged questions.")
        dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        print(json.dumps(dict(model=model.name,sha256=checksum,summary=summary)),flush=True)

if __name__=="__main__":main()
