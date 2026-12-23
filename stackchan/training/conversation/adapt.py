"""Fine-tune the v5 model, preserving its output distribution on older conversations."""
import argparse
import hashlib
import itertools
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'tiny_lm'))
from prepare_bpe import dialogue_row
from export_bpe import export
import train as core


def examples(stage=3, follow=False, broad=False):
    skip = {r.split('\t')[-1] for r in (HERE / 'probes.tsv').read_text().splitlines()}
    for row in (HERE.parent / 'probes.tsv').read_text().splitlines():
        skip.add(row.split('\t')[2])
    folder = HERE.parent / "conversation2" if follow else HERE
    if follow:
        skip.update(r.split('\t')[-1] for r in (folder / 'probes.tsv').read_text().splitlines())
    groups = {}
    seen = {}
    patterns = (folder / 'patterns.tsv').read_text().splitlines()
    for row in patterns:
        if row.startswith('# stage ') and int(row.split()[-1]) > stage:
            break
        if not row or row.startswith('#'):
            continue
        topic, answer, parts = row.split('\t')
        for words in itertools.product(*(s.split('|') for s in parts.split())):
            text = ''.join(words).replace('~','')
            prefixes = ('', 'ねえ', 'あのね', 'ねえねえ', 'すたっくちゃん', 'ちょっと')
            if follow:
                prefixes += (('きみは', 'きみわ', 'とっても', 'すごく', 'きょうも', 'ほんとに')
                             if topic in ('praise','like','negative') else
                             ('やあ','ねー','それじゃ','もうちょっと','おーい','ねえねえねえ'))
            if broad:
                prefixes += ('きみって','ほんとに','やっぱり','とても','なんか','さっきより','いつも',
                             'ちょっとだけ','きょうから','すたっくちゃんって','またこんど','ずっと',
                             'わたしと','このまま','おひさまみたいに','すたっくちゃんきょうも',
                             'きみのこと','きみのことが','ぼくはきみが','あのねすたっくちゃん')
            for prefix in prefixes:
                if prefix and ((topic == 'call' and not follow) or text.startswith(prefix)):
                    continue
                endings = ('', 'ね', 'よ', 'なあ', 'だね', 'なの', 'かな') if broad else ('', 'ね')
                for ending in endings:
                    if ending and text.endswith(('ね','よ','な','う','た','ん','いの','です')) and ending!='ね':
                        continue
                    q = prefix + text + ending
                    if q in skip or q.endswith('ねね') or q in seen:
                        continue
                    seen[q] = answer
                    groups.setdefault(topic, []).append((q, answer))
    return groups


def contrasts(stories=False, listening=False, endings_set=None, requests=False):
    folder = HERE.parent / ('conversation4' if stories else 'conversation3')
    if listening:
        folder = HERE.parent / 'conversation5'
    if endings_set:
        folder = HERE.parent / 'conversation6'
    skip = set()
    if requests:
        for file in ('probes.tsv', 'held.tsv'):
            skip.update(x.split('\t')[-1] for x in (folder/file).read_text().splitlines())
        folder = HERE.parent / 'conversation7'
    if endings_set:
        for file in ('probes.tsv', 'held.tsv'):
            skip.update(x.split('\t')[-1] for x in (HERE.parent/'conversation5'/file).read_text().splitlines())
    if listening:
        for file in ('probes.tsv', 'held.tsv'):
            skip.update(x.split('\t')[-1] for x in (HERE.parent/'conversation4'/file).read_text().splitlines())
    for path in [HERE / 'probes.tsv', HERE.parent / 'conversation2/probes.tsv',
                 HERE.parent / 'conversation2/held.tsv', folder / 'probes.tsv']:
        skip.update(r.split('\t')[-1] for r in path.read_text().splitlines())
    skip.update(r.split('\t')[2] for r in (HERE.parent / 'probes.tsv').read_text().splitlines())
    if stories:
        for file in ('probes.tsv', 'held.tsv'):
            skip.update(x.split('\t')[-1] for x in (HERE.parent/'conversation3'/file).read_text().splitlines())
    groups = {}
    patterns = (folder / 'patterns.tsv').read_text().splitlines()
    if endings_set == 'paired':
        patterns = patterns[:patterns.index('# Additional everyday topics')]
    for row in patterns:
        if not row or row.startswith('#'):
            continue
        topic, answer, parts = row.split('\t')
        prefixes = ('', 'ねえ', 'あのね', 'ぼく', 'わたし', 'きいて', 'すたっくちゃん', 'じつは')
        endings = ('', 'よ', 'な', 'んだ', 'んだよ', 'の', 'けど') if topic != 'echo' else ('',)
        if stories:
            prefixes = ('', 'ねえ', 'あのね', 'きいて', 'すたっくちゃん', 'じつは', 'えっと',
                        'ねえねえ', 'そういえば', 'きいてよ', 'ちょっと', 'あのさ')
            if topic in ('joy', 'sad', 'worry', 'alone', 'praise', 'wish'):
                prefixes += ('きょうは', 'きょーわ', 'ぼくは', 'わたしは', 'さっき', 'きのう', 'きょうね')
            endings = ('', 'よ', 'ね', 'んだ', 'んだよ', 'の') if topic not in ('memory','vision') else ('','な','ね')
        if listening:
            prefixes = ('', 'ねえ', 'あのね', 'きょう', 'ぼくは', 'わたしは', 'きょうは',
                        'さっきから', 'すたっくちゃん', 'きょうわ', 'あのさ', 'ねえねえ')
            endings = ('', 'な', 'なあ', 'よ', 'ね', 'んだけど')
        for words in itertools.product(prefixes, *(p.split('|') for p in parts.split()), endings):
            q = ''.join(words).replace('~', '')
            if q not in skip:
                groups.setdefault(topic, []).append((q, answer))
                skip.add(q)
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--stage', type=int, choices=(1, 2, 3), required=True)
    ap.add_argument('--steps', type=int, default=640)
    ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--seed', type=int, default=2312)
    ap.add_argument('--retain', type=float, default=2.)
    ap.add_argument('--follow', type=Path, help="Previous adaptation directory")
    ap.add_argument('--contrast', action='store_true', help='Continue from conversation2')
    ap.add_argument('--stories', action='store_true', help='Continue from conversation3')
    ap.add_argument('--endings', choices=('paired', 'all'), help='Continue from conversation5')
    ap.add_argument('--listening', action='store_true', help='Continue from conversation4')
    ap.add_argument('--replay-ce', type=float, default=0.)
    ap.add_argument('--dropout', type=float, default=.06)
    ap.add_argument('--freeze', type=int, default=0, choices=range(4))
    ap.add_argument('--broad', action='store_true')
    ap.add_argument('--requests', action='store_true', help="Train on invitations and refusals")
    args = ap.parse_args()
    if args.requests and args.endings != 'all':
        ap.error('--requests requires --endings all')
    args.out.mkdir(parents=True, exist_ok=False)
    replay = args.cache / 'stackchan-slm-v4/data-4'
    v5 = args.cache / 'stackchan-slm-v5'
    parent = v5 / 'avg-varied-subword'
    assert hashlib.sha256((parent/'model.bin').read_bytes()).hexdigest() == 'ff6c4c0c39f943d1fbd782f4acc329ae38ee9f558a1975768ba014af38f9aed7'
    if args.endings:
        if not (args.follow and args.listening and args.stories and args.contrast):
            ap.error('--endings requires --listening, --stories, --contrast and --follow')
        parent = args.follow
        expected = ('bb6aa5680a9b35026b68f601449b2339527ca69ba3f225fdb25d16952c495619' if args.requests
                    else '15e0e2d0733a99fecaee979a70e18d2757801339c728651e9bab911b451180a8')
        assert hashlib.sha256((parent/'model.bin').read_bytes()).hexdigest() == expected
    elif args.listening:
        if not (args.follow and args.stories and args.contrast):
            ap.error('--listening requires --stories, --contrast and --follow')
        parent = args.follow
        assert hashlib.sha256((parent/'model.bin').read_bytes()).hexdigest() == '85d97cf927c09278daa17562c2e28710dba10d771b54e60a0d529d81f7e40be2'
    elif args.stories:
        if not args.contrast or not args.follow:
            ap.error('--stories requires --contrast and --follow')
        parent = args.follow
        assert hashlib.sha256((parent/'model.bin').read_bytes()).hexdigest() == '2ed7b50c8352531c467750d72a1fde28d5cbbdfaa697263ae2c2710be4562142'
    elif args.contrast:
        assert args.follow
        parent = args.follow
        assert hashlib.sha256((parent/'model.bin').read_bytes()).hexdigest() == '08d5dcff99db63b135715cca5e77a0593e0b28f1ec99910872a036e0b3841519'
    elif args.follow:
        parent = args.follow
        assert hashlib.sha256((parent/'model.bin').read_bytes()).hexdigest() == 'b15cbbface8ad2c1c2ccd78e4f73f0a1a2fecfde9ea124782a7e68e48d5eb664'
    tok = Tokenizer.from_file(str(replay/'tokenizer.json'))
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    core.D, core.H, core.FF, core.V, core.T = 256, 8, 768, 1024, 96
    state = load_file(str(parent/'model.safetensors'))
    student = core.LM(args.dropout).cuda()
    student.load_state_dict(state)
    if args.freeze:
        student.emb.requires_grad_(False)
        student.pos.requires_grad_(False)
        student.blocks[:args.freeze].requires_grad_(False)
    teacher = core.LM().cuda().eval().requires_grad_(False)
    teacher.load_state_dict(state)
    length = 40
    groups = examples(args.stage, follow=bool(args.follow), broad=args.broad)
    if args.follow:
        for topic, items in examples(2).items():
            if topic not in groups:
                groups["keep-" + topic] = items
    if args.contrast:
        groups = {'keep-' + k: v for k, v in groups.items()}
        groups.update(contrasts())
    if args.stories:
        groups = {'keep-' + k: v for k, v in groups.items()}
        groups.update(contrasts(stories=True))
    if args.listening:
        groups = {'keep-' + k: v for k, v in groups.items()}
        groups.update(contrasts(stories=True, listening=True))
    if args.endings:
        groups = {'keep-' + k: v for k, v in groups.items()}
        groups.update(contrasts(stories=True, listening=True, endings_set=args.endings))
    if args.requests:
        groups = {'keep-' + k: v for k, v in groups.items()}
        groups.update(contrasts(stories=True, listening=True, endings_set='all', requests=True))
    print('training rows', sum(map(len,groups.values())), flush=True)
    rows = []
    for topic, items in groups.items():
        weights = [8 if args.broad and len(q)<9 else 4 if not q.startswith(('すたっくちゃん','ねえ','あのね','ちょっと')) else 1 for q,_ in items]
        count = 128 if args.follow and topic.startswith("keep-") else 512
        rows.extend(dialogue_row(tok, q, a) for q, a in rng.choices(items, weights=weights, k=count))
    def tensors(x, y):
        assert x.shape[1] >= length and y.shape[1] >= length
        ok = (y[:,length:] == -100).all(axis=1)
        return tuple(torch.as_tensor(t[ok,:length], device='cuda', dtype=torch.long) for t in (x,y))
    new = tensors(*(np.asarray(t) for t in zip(*rows)))
    assert len(new[0])==len(rows)
    old = tensors(*(np.load(replay/(k+'-train.npy')) for k in ('dialogue','labels')))
    pairs = np.load(v5/'pairs.npz')
    names = tensors(pairs['x'],pairs['y'])
    def sample(data, n):
        ids = torch.randint(len(data[0]), (n,), device='cuda')
        return [t[ids] for t in data]
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=.025, fused=True)
    for i in range(1,args.steps+1):
        opt.param_groups[0]['lr'] = args.lr*min(1,i/40)*(.6+.4*math.cos(math.pi*i/args.steps))
        x, y = [torch.cat(group) for group in zip(sample(old,36),sample(names,12),sample(new,32))]
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred = student(x)
            ref = teacher(x[:48])
        loss = F.cross_entropy(pred[48:].float().flatten(0,1),y[48:].flatten())
        # Keep the old distribution, including uncertain alternatives, on replay answers.
        target = (y[:48] != -100).float()
        t = 1.6
        kl = F.kl_div(F.log_softmax(pred[:48].float()/t,-1),
                      F.softmax(ref.float()/t,-1), reduction='none').sum(-1)
        weights = target * (1 + 2*(target.cumsum(1)==1))
        total = loss + args.retain*t*t*(kl*weights).sum()/weights.sum()
        if args.replay_ce:
            total = total + args.replay_ce * F.cross_entropy(pred[:48].float().flatten(0,1), y[:48].flatten())
        total.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),1.)
        opt.step()
        if i in (1,40,80,160,320,480,args.steps):
            folder=args.out/str(i)
            folder.mkdir()
            pack = core.LM().eval()
            pack.load_state_dict(student.state_dict())
            save_file(pack.state_dict(),str(folder/'model.safetensors'))
            export(pack,tok,folder/'model.bin')
            print(i,round(loss.item(),5),round(total.item(),5),flush=True)


if __name__=='__main__':
    main()
