"""Prepare v3 replay + original contrastive/copy data without reading user audio."""
import argparse
import hashlib
import json
import re
import random
import shutil
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from dialogue_data import Kana
from prepare_bpe import dialogue_row
from robust_data import CASES,TRAIN_NAMES,DEV_NAMES,TRAIN_WORDS,DEV_WORDS,MORE_QUESTIONS,long_marks,key

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--synthetic-copy",type=int,default=0)
    p.add_argument("--copy-template-version",type=int,choices=(1,2),default=1)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    tok=Tokenizer.from_file(str(args.base/"tokenizer.json"));convert=Kana()
    old_train=[json.loads(s) for s in (args.base/"train.jsonl").read_text().splitlines()]
    old_dev=[json.loads(s) for s in (args.base/"dev.jsonl").read_text().splitlines()]
    authored={"train":[],"dev":[]}
    def add(split,group,q,a,raw=False):
        authored[split].append(dict(group="v3_"+group,question=q,question_kana=q if raw else convert(q),
            answer=a,answer_kana=a if raw else convert(a),source="Original v3 authored synthetic training material, MIT"))
    for name,train,dev,answer in CASES:
        for q in train.split("|"):add("train",name,q,answer)
        if args.synthetic_copy:
            for q in MORE_QUESTIONS[name].split("|"):add("train",name,q,answer)
        for q in dev.split("|"):add("dev",name,q,answer)
    for split,names,words in [("train",TRAIN_NAMES,TRAIN_WORDS),("dev",DEV_NAMES,DEV_WORDS)]:
        templates=(["名前は{}だよ。名前を言って","私は{}です。私の名前を答えて",
                    "{}と呼んでね。名前は何だった","私の名前は{}。何と呼んでくれる"] if split=="train" else
                   ["{}という名前です。私の名前をもう一度言って"])
        for name in names:
            for q in templates:add(split,"copy_name",q.format(name),name+"だね。")
        for i,name in enumerate(names):
            for offset in (1,3,5):
                before=names[(i+offset)%len(names)]
                templates=(["名前は{}。違った、{}だよ。今の名前は","{}と言ったけど、正しくは{}です。名前を言って",
                            "名前は{}でした。今は{}です。今の名前を教えて"] if split=="train" else
                           ["名前を{}から{}に直します。今の名前は何だった"])
                for q in templates:add(split,"correct_name",q.format(before,name),name+"だね。")
        templates=(["{}と言って","{}とだけ答えて","一言で{}と返して"] if split=="train" else
                   ["{}、と一言だけ言ってほしい"])
        for word in words:
            for q in templates:add(split,"repeat_word",q.format(word),word)
    if args.synthetic_copy:
        # Synthetic pronounceable strings, not real people's records. Hold out
        # dev name/word values; the replay corpus can still contain their syllables.
        rng=random.Random(20261018)
        blocked={convert(s) for s in DEV_NAMES+DEV_WORDS}
        values=set()
        alphabet=list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわ")
        while len(values)<args.synthetic_copy:
            s="".join(rng.choices(alphabet,k=rng.choice((2,2,3,4))))
            if s not in blocked:values.add(s)
        values=sorted(values)
        for i,value in enumerate(values):
            partner=values[(i+137)%len(values)]
            add("train","copy_general","わたしのなまえわ"+value+"です。なまえおいって",value+"だね。",raw=True)
            add("train","copy_general","なまえわ"+value+"だよ。わたしのなまえわなに",value+"だね。",raw=True)
            add("train","correct_general","なまえわ"+partner+"。まちがえた。"+value+"です。いまのなまえわ",value+"だね。",raw=True)
            add("train","repeat_general",value+"とだけいって",value,raw=True)
            if args.copy_template_version==2:
                add("train","copy_general",value+"とよんでね。なまえおおしえて",value+"だね。",raw=True)
                add("train","copy_general",value+"がわたしのなまえです。なんてよぶ",value+"だね。",raw=True)
                add("train","copy_general","じこしょおかいします。わたしわ"+value+"です。なまえわ",value+"だね。",raw=True)
                add("train","correct_general","なまえお"+partner+"から"+value+"にかえます。いまのなまえわ",value+"だね。",raw=True)
                add("train","correct_general","なまえわ"+partner+"でわなく"+value+"だよ。なまえおいって",value+"だね。",raw=True)
                add("train","correct_general",partner+"といったけどちがいます。なまえわ"+value+"だよ。なまえわなに",value+"だね。",raw=True)
                add("train","repeat_general",value+"とひとことだけこたえて",value,raw=True)
                add("train","repeat_general",value+"といってほしいな",value,raw=True)
    # Preserve old dev wording; new dev and its long-vowel forms are held out too.
    dev=old_dev+authored["dev"]
    held={key(r["question_kana"]) for r in dev}
    held.update(key(long_marks(r["question_kana"])) for r in dev)
    train=[];filtered=0;seen={};new_unique=0
    def append(row,repeats):
        nonlocal filtered
        k=key(row["question_kana"])
        if k in held:filtered+=repeats;return
        if k in seen and seen[k]!=row["answer_kana"]:
            raise ValueError(("Conflicting answers",row["question"]))
        seen[k]=row["answer_kana"]
        dialogue_row(tok,row["question_kana"],row["answer_kana"])
        train.extend([row]*repeats)
    # Replay once; augment phonetic notation without changing answers.
    for row in old_train:
        append(row,3 if args.synthetic_copy else 1)
    # Add long-vowel variants only once per distinct old question.
    distinct={r["question_kana"]:r for r in old_train}
    for row in distinct.values():
        q=long_marks(row["question_kana"])
        if q!=row["question_kana"]:append({**row,"question_kana":q},2)
    for row in authored["train"]:
        new_unique+=1
        synthetic=row["group"].endswith(("_general"))
        for prefix in (("",) if synthetic else ("","ねえ。","あのね。")):
            for q in dict.fromkeys((row["question_kana"],long_marks(row["question_kana"]))):
                append({**row,"question_kana":prefix+q},2 if synthetic else 4)
    for split,rows in [("train",train),("dev",dev)]:
        pairs=[dialogue_row(tok,r["question_kana"],r["answer_kana"]) for r in rows]
        (args.out/f"{split}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
        np.save(args.out/f"dialogue-{split}.npy",np.array([p[0] for p in pairs],dtype=np.uint16))
        np.save(args.out/f"labels-{split}.npy",np.array([p[1] for p in pairs],dtype=np.int16))
    shutil.copyfile(args.base/"tokenizer.json",args.out/"tokenizer.json")
    manifest=dict(train_rows=len(train),dev_rows=len(dev),old_dev_rows=len(old_dev),
        new_families=len(CASES),authored_train_rows=new_unique,new_dev_rows=len(authored["dev"]),
        distinct_training_readings=len(seen),filtered_held_out_rows=filtered,
        synthetic_copy_values=args.synthetic_copy,
        copy_template_version=args.copy_template_version,
        parent_train_sha256=hashlib.sha256((args.base/"train.jsonl").read_bytes()).hexdigest(),
        parent_dev_sha256=hashlib.sha256((args.base/"dev.jsonl").read_bytes()).hexdigest(),
        seed_source_sha256=hashlib.sha256((ROOT/"tiny_lm/robust_data.py").read_bytes()).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        warning="Development wording/value splits; known families. Not independent open-domain accuracy. Inherits parent model/data restrictions. No user audio or transcripts.")
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    convert.close();print(json.dumps(manifest),flush=True)

if __name__=="__main__":main()
