"""Build the K151 experimental kana front end from the pinned mio and a trained Fast student."""
from pathlib import Path
import json, sys, hashlib, re, zlib
root = Path(__file__).resolve().parents[3]
cache = root / ".cache/chibi-lab"
work = Path(sys.argv[1])
dest = cache / "lexibit"
dest.mkdir(exist_ok=True)
layout = (cache/"chibi_layout.inc").read_text()
moras = json.loads('['+re.search(r'const moras\[\] = \{(.*?)\};',layout)[1]+']')
pairs = re.findall(r'\{(\d+),(\d+)\}',layout.split('int moraPhones[][2] = {')[1].split('};')[0])
assert len(moras) == len(pairs)
enc = (cache/'210000.bin').read_bytes()[:1873280]
student = (cache/'9b0000.bin').read_bytes()[:375104]
assert hashlib.sha256(enc).hexdigest()=='da208e9225638b76d7bdc5056d11d458ac6b14eb6b503d11599ce79047740392'
assert hashlib.sha256(student).hexdigest()=='fca790197b27c8ca6ae9df888d1e93933febafb00314cf4a83e9dbe07cbd0e34'
weights = (work/'experiment/lex.bin').read_bytes()
assert len(weights)==174952
noise = (work/'experiment/white.bin').read_bytes()
assert len(noise)==393216
regions=[(0x210000,enc),(0x833000,weights+bytes(-len(weights)%128)+noise),(0x9b0000,student)]
with (dest/'lex.inc').open('w') as out:
 def emit(x):print(x,file=out)
 emit('constexpr int noiseOffset = '+str(len(regions[1][1])-len(noise))+';')
 emit('constexpr Region regions[] = {')
 for address, buf in regions:
  (dest/f'{address:x}.bin').write_bytes(buf)
  emit(f'{{{address},{len(buf)},{zlib.crc32(buf)}u}},')
 emit('};')
 emit('constexpr Kana kana[] = {')
 for m,(c,v) in sorted(zip(moras,pairs),key=lambda x:len(x[0]),reverse=True):
  if int(v): emit(f'{{"{m}",{c},{v}}},')
 emit('};')
 # Store just pitch and boundary bits, never a waveform or a replacement reading.
 emit('constexpr Entry overrides[] = {')
 def units(seq):
  out=[]
  for x in seq:
   y=x//4
   if y in (3,5) and out:out[-1]|=4 if y==3 else 8
   elif 8<=y<=17 or y in (35,36):out.append(x%4)
  if out:out[-1]&=3
  return out
 def norm(seq):
  x=[(v//4-8)%5+8 if v//4<18 else v//4 for v in seq if v//4>=8]
  for i in range(1,len(x)):
   if (x[i-1],x[i]) in ((12,10),(11,9)):x[i]=x[i-1]
  return x
 rows=json.loads((work/'fast-display.json').read_text())
 current=(work/'current.tsv').read_text().splitlines()
 counts=0
 for d,row in zip(rows,current):
  if d['set']!='captions':continue
  old,_,n,_=row.split('\t')
  b=d['bytes']
  if int(n)<=0 or norm(bytes.fromhex(old))!=norm(b):continue
  labels=''.join(format(i,'x') for i in units(b))
  emit('{"'+d["k"]+'","'+labels+'"},')
  counts+=1
 emit('};')
 print('annotations',counts,'regions',[(hex(a),len(x)) for a,x in regions])
