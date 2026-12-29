# SPDX-License-Identifier: Apache-2.0
# EDL2 field numbers from ESP-DL 3.3.13, fbs_loader/espdl.fbs. Based on stackchan/tests/ralomi_ops_test.py.
from pathlib import Path
from struct import unpack_from
import sys
def read(data):
 def i(p,fmt='I'):return unpack_from('<'+fmt,data,p)[0]
 def ref(p):return p+i(p)
 def f(t,k):
  v=t-i(t,'i'); off=4+2*k
  if off>=i(v,'H'):return 0
  a=i(v+off,'H')
  return t+a if a else 0
 def field(t,k):
  p=f(t,k)
  return ref(p) if p else 0
 def seq(t,k):
  p=field(t,k)
  return [ref(p+4+4*j) for j in range(i(p))] if p else []
 def name(p):return data[p+4:p+4+i(p)].decode()
 def longs(t,k):
  p=field(t,k)
  return [i(p+4+8*j,'q') for j in range(i(p))] if p else []
 graph=field(ref(16),7)
 tensors={}
 for k in (2,8,9):
  for t in seq(graph,k):
   x=name(field(t,6));raw=field(t,8)
   tensors[x]=longs(t,0),longs(t,13),raw+4,i(f(t,1),'B'),i(raw)*16
 for k in (4,5,6):
  for v in seq(graph,k):
   t=field(field(v,1),1)
   ds=[i(f(field(d,0),1),'q') for d in seq(field(t,1),0)]
   x=name(field(v,0))
   tensors[x]=ds,longs(v,3),None,i(f(t,0),'B'),0
 ops=[]
 for n in seq(graph,0):
  attrs={}
  for t in seq(n,5):
   attrs[name(field(t,0))]=i(f(t,5),'q') if f(t,5) else i(f(t,4),'f') if f(t,4) else longs(t,11) if f(t,11) else name(field(t,6)) if field(t,6) else None
  ops.append((name(field(n,3)),list(map(name,seq(n,0))),name(seq(n,1)[0]),attrs))
 return tensors,ops

# Resolve the graph at build time. Emit one 40 ms step at a time: the
# Concat + Slice nodes read from 8 previous projected rows per block.
import hashlib
def emit(data):
 assert len(data)==4334768 and hashlib.sha256(data).hexdigest()=='80db75b2ed89e74948eeac0259919ea5a49cd684d5f14c7c94d5aee5a0c4323c'
 ts,ops=read(data)
 assert len(ops)==293
 def exp(x):
  assert len(ts[x][1])==1
  return ts[x][1][0]
 def param(x):
  shape,_,offset,dtype,size=ts[x]
  assert dtype==5 and offset%16==0 and offset+size<=len(data)
  return f'weights({offset})'
 def scale(e):return '0x1p%df'%e
 assert exp('log_mel_features')==-10 and exp('logits')==-7
 assert [op[0] for op in ops[:2]]==['Slice','Reshape']
 register={ops[1][2]:'frame'}
 seq=[]
 pack=[]
 history={}
 for j,(o,inputs,out,attr) in enumerate(ops[2:],start=2):
  a=inputs[0]
  width=ts[out][0][-1]
  assert width<=320
  r=register[out]=f'row[{j}]'
  if j>=285:
   assert o=='Slice' and out=='next_state_'+str(j-285)
   continue
  if o=='Concat':
   block=int(a.split('_')[1])
   assert exp(a)==exp(inputs[1])==exp(out)
   history[out]=(block,register[inputs[1]])
   continue
  if o=='Slice':
   delay=8-unpack_from('<i',data,ts[inputs[1]][2])[0]
   assert 1<=delay<=8 and width==216
   register[out]=f'history[{history[a][0]}][(pos+{8-delay})&7]'
   continue
  if o=='MatMul':
   b=inputs[1]
   k,n=ts[b][0]
   assert attr['input1_layout']=='packed' and n==width and k%8==0 and attr['activation']=='Linear'
   # Two signed int16 products fit each SIMD lane unless both pairs
   # multiply -32768 by -32768. This graph has no such weights.
   assert min(unpack_from(f'<{k*n}h',data,ts[b][2]))>-32768
   pack.append(f'unpack({param(b)},{k},{n});')
   seq.append(f'linear({register[a]},{param(b)},{r},{k},{n},{exp(out)-exp(a)-exp(b)});')
  elif o=='LayerNormalization':
   b,c=inputs[1:]
   assert attr['axis']==-1 and abs(attr['epsilon']-1e-5)<1e-10
   seq.append(f'norm({register[a]},{param(b)},{param(c)},{r},{width},{scale(exp(a))},{scale(exp(b)-exp(out))},{scale(exp(c)-exp(out))});')
  elif o=='Mul':
   b=inputs[1]
   seq.append(f'mul({register[a]},{param(b)},{r},{width},{exp(out)-exp(a)-exp(b)});')
  elif o=='RequantizeLinear':
   seq.append(f'rescale({register[a]},{r},{width},{exp(out)-exp(a)});')
  elif o=='Relu':
   assert exp(a)==exp(out)
   seq.append(f'relu({register[a]},{r},{width});')
  elif o=='Add':
   b=inputs[1]
   assert exp(a)==exp(b)==exp(out)
   other=register[a] if a in register else param(a)
   seq.append(f'add({other},{register[b]},{r},{width});')
  else:raise ValueError(o)
 assert len(set(pack))==len(pack)==26 and len(history)==8
 for block,src in history.values():
  seq.append(f'std::memcpy(history[{block}][pos],{src},216*sizeof(I));')
 print('static void prepare(){\n'+'\n'.join(pack)+'\n}')
 print('static I* step(const I* frame,int pos){\n'+'\n'.join(seq)+'\nreturn '+register["logits"]+';\n}')

if __name__=='__main__':emit(Path(sys.argv[1]).read_bytes())
