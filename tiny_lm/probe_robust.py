"""Run authored text probes through the actual native W8A8 neural generator."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from dialogue_data import Kana
from robust_data import long_marks

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True);p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    convert=Kana();results=[]
    for row in json.loads(args.cases.read_text())["cases"]:
        kana=convert(row["question"]);item=dict(row,question_kana=kana)
        for variant,q in [("canonical",kana),("long_marks",long_marks(kana))]:
            run=subprocess.run([str(args.native.resolve()),str(args.model.resolve()),q],capture_output=True,text=True,timeout=15)
            item[variant]=dict(text=run.stdout.strip(),terminated=run.returncode==0)
        results.append(item);print(json.dumps(item,ensure_ascii=False),flush=True)
    report=dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),cases=results,
        warning="Agent-authored text probes, not independent human dialogue accuracy. Current neural runtime; no knowledge table, audio or device timing.")
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    convert.close()

if __name__=="__main__":main()
