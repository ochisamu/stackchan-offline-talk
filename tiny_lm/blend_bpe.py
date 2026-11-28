"""Interpolate same-architecture parent/tuned weights, then export W8A8.

This is an offline candidate, never a runtime ensemble or lookup-table change.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
import train as core
from export_bpe import export

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--tuned",type=Path,required=True)
    p.add_argument("--alpha",type=float,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if not 0<=args.alpha<=1:p.error("alpha must be 0..1")
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    parent=load_file(str(args.parent));tuned=load_file(str(args.tuned))
    if set(parent)!=set(tuned):raise ValueError("State dictionary mismatch")
    state={}
    for name,x in parent.items():
        y=tuned[name]
        if x.shape!=y.shape:raise ValueError(("Shape mismatch",name))
        state[name]=torch.lerp(x,y,args.alpha).contiguous()
    core.D=256;core.H=8;core.FF=768;core.V=1024;core.T=96
    torch.set_num_threads(2)
    model=core.LM().eval();model.load_state_dict(state)
    save_file(state,str(args.out/"model.safetensors"))
    packed=export(model,Tokenizer.from_file(str(args.tokenizer)),args.out/"model.bin")
    report=dict(alpha=args.alpha,parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),
        tuned_sha256=hashlib.sha256(args.tuned.read_bytes()).hexdigest(),packed=packed,
        note="Single blended neural model. Parent model/data restrictions remain.")
    (args.out/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)

if __name__=="__main__":main()
