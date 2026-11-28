"""Local E5 training targets. No inference-time teacher, retrieval or device cost."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModel

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--fetch-teacher",action="store_true");args=p.parse_args()
    target=args.data/"semantic-vectors.npy"
    if target.exists():raise FileExistsError(target)
    if args.fetch_teacher:
        from huggingface_hub import snapshot_download
        snapshot_download("intfloat/multilingual-e5-small",
            revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",token=False,
            local_dir=args.teacher,max_workers=2,
            allow_patterns=["model.safetensors","config.json","tokenizer.json",
                "tokenizer_config.json","special_tokens_map.json","README.md","LICENSE"])
    rows=[json.loads(s) for s in (args.data/"train.jsonl").read_text().splitlines()]
    active=np.array([not r["group"].endswith("_general") for r in rows],dtype=np.bool_)
    texts=list(dict.fromkeys(r["question"] for r,on in zip(rows,active) if on))
    index={s:i for i,s in enumerate(texts)}
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.teacher,local_files_only=True,trust_remote_code=False)
    teacher=AutoModel.from_pretrained(args.teacher,local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval()
    vectors=[];start=time.monotonic()
    with torch.inference_mode():
        for off in range(0,len(texts),128):
            x=tok(["query: "+s for s in texts[off:off+128]],padding=True,truncation=True,
                max_length=128,return_tensors="pt").to("cuda")
            h=teacher(**x).last_hidden_state.float();mask=x["attention_mask"].unsqueeze(-1)
            v=F.normalize((h*mask).sum(1)/mask.sum(1),dim=-1)
            vectors.append(v.cpu().numpy().astype(np.float16))
    vectors=np.concatenate(vectors)
    aligned=np.zeros((len(rows),384),dtype=np.float16)
    for i,(row,on) in enumerate(zip(rows,active)):
        if on:aligned[i]=vectors[index[row["question"]]]
    np.save(target,aligned);np.save(args.data/"semantic-mask.npy",active)
    report=dict(teacher="intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        rows=len(rows),active_rows=int(active.sum()),distinct_teacher_questions=len(texts),
        seconds=time.monotonic()-start,
        train_sha256=hashlib.sha256((args.data/"train.jsonl").read_bytes()).hexdigest(),
        vectors_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        teacher_model_sha256=hashlib.sha256((args.teacher/"model.safetensors").read_bytes()).hexdigest(),
        warning="Training-only targets. Synthetic copy strings excluded. Teacher never reads dev/audit or runs on the device.")
    (args.data/"semantic-manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)

if __name__=="__main__":main()
