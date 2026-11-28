"""Local comparison of pinned JMicro and the current device's native C LM.

No device writes. No audio or prompts are uploaded. Quantized mode, if selected,
is weight-only groupwise INT4 simulated with dequantized FP32 matrices on PC;
it is NOT an ESP32 implementation, speed measurement, or packed deployment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from fetch_jmicro import DEST,REPO,REVISION,main as fetch

def quantize_weights(model,group=32):
    import torch
    stored=0;matrix_elements=0;changed=0;errors=[]
    with torch.no_grad():
        # Named parameters de-duplicates the tied embedding/output matrix.
        for name,param in model.named_parameters():
            if param.ndim!=2:
                stored+=param.numel()*4
                continue
            if param.shape[-1]%group:
                raise ValueError(f"Unsupported group shape: {name}")
            x=param.detach().float().reshape(-1,group)
            # A zero/all-tiny group must not turn into a zero FP16 divisor.
            scale=(x.abs().amax(-1,keepdim=True)/7).clamp_min(torch.finfo(torch.float16).tiny)
            # Store FP16 scales in the simulated format too.
            scale=scale.half().float()
            q=(x/scale).round().clamp(-7,7)
            restored=(q*scale).reshape_as(param)
            errors.append(float((param-restored).square().mean()))
            param.copy_(restored)
            stored+=(param.numel()+1)//2+scale.numel()*2
            matrix_elements+=param.numel();changed+=1
    return dict(scheme="symmetric W4, groups of 32, FP16 scales; FP32 CPU simulation",
                matrix_parameters=matrix_elements,matrices=changed,
                packed_tensor_bytes_estimate=stored,
                max_matrix_mean_square_error=max(errors),not_a_runtime_or_file=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current-model",type=Path,required=True)
    p.add_argument("--current-native",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--int4",action="store_true")
    p.add_argument("--context",type=int,default=128)
    p.add_argument("--max-new",type=int,default=32)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    if args.context<=args.max_new or args.context>1024: p.error("Invalid context budget")
    fetch()
    sys.path.insert(0,str(DEST/"src"))
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from jmicro.model import JMicroModel
    from jmicro.tokenizer import Tokenizer
    from jmicro.chat_evaluation import generate_reply
    from dialogue_data import Kana
    torch.set_num_threads(2);torch.manual_seed(42)
    model=JMicroModel.load(DEST).eval()
    model.config=dict(model.config,max_position_embeddings=args.context)
    tokenizer=Tokenizer(DEST/"tokenizer/tokenizer.model")
    quantization=quantize_weights(model) if args.int4 else None
    converter=Kana()
    cases=json.loads((ROOT/"tiny_lm/jmicro_cases.json").read_text())["cases"]
    records=[]
    for case in cases:
        row=dict(case)
        try:
            kana=converter(case["question"])
            row["kana"]=kana
            start=time.perf_counter()
            current=subprocess.run([str(args.current_native.resolve()),
                str(args.current_model.resolve()),kana],capture_output=True,text=True,timeout=30)
            row["current"]=dict(text=current.stdout.strip(),status=current.returncode,
                metrics=current.stderr.strip(),pc_ms=round((time.perf_counter()-start)*1000,1))
        except ValueError as e:
            kana=None
            row["current"]=dict(error=str(e))
        for key,prompt in (("jmicro_ja",case["question"]),("jmicro_kana",kana)):
            if prompt is None:continue
            start=time.perf_counter()
            try:
                with sdpa_kernel(SDPBackend.MATH),torch.inference_mode():
                    output=generate_reply(model,tokenizer,[dict(role="user",content=prompt)],
                        "cpu","fp32",args.max_new,True)
                row[key]=dict(text=output["text"],stop=output["stop_reason"],
                    valid_utf8=output["valid_utf8"],tokens=output["generated_tokens"],
                    prompt_tokens=output["prompt_tokens"],
                    full_input_retained=output["full_history_retained"],
                    pc_ms=round((time.perf_counter()-start)*1000,1))
            except ValueError as e:
                row[key]=dict(error=str(e))
        records.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    converter.close()
    config=model.config
    kv_per_token=config["num_hidden_layers"]*2*config["num_key_value_heads"]*config["head_dim"]
    report=dict(repo=REPO,revision=REVISION,parameters=sum(p.numel() for p in model.parameters()),
        current_model_sha256=hashlib.sha256(args.current_model.read_bytes()).hexdigest(),
        context=args.context,max_new=args.max_new,quantization=quantization,
        kv_fp16_bytes=args.context*kv_per_token*2,
        kv_fp32_bytes=args.context*kv_per_token*4,
        warnings=["CPU only; no device deployment or timing.",
                  "Authored 24-case development probe; exposure to similar training cases unknown.",
                  "Current native LM excludes the device knowledge table.",
                  "Different tokenizers and output budgets; do not interpret as standardized accuracy.",
                  "FP32/math greedy, not the upstream BF16 evaluation setting."],cases=records)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    main()
