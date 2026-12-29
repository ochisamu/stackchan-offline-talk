# SPDX-License-Identifier: Apache-2.0
"""Extract standalone networks from the project's original paired archives."""
from pathlib import Path
import re,sys
from share import read,write
for n,src in [(4,sys.argv[1]),(6,sys.argv[1]),(9,sys.argv[2])]:
    weights,cfg=read(src)
    prefix='full.' if n>4 else ''
    tensors={k[len(prefix):]:v for k,v in weights.items() if k.startswith('full.')==(n>4)}
    assert sum(k.endswith('attn.norm.bias') for k in tensors)==n
    if n>4:
        cfg=re.sub(rb'full_layers\t9\n',b'',cfg)
        cfg=cfg.replace(b'encoder_layers\t4',b'encoder_layers\t%d'%n)
        cfg=cfg.replace(b'stream_chunk\t20',b'stream_chunk\t0')
    write(tensors,cfg,Path(__file__).resolve().parents[1]/'assets'/f'asr{n}.bin',9000000)
