# Train on the Fast bridge's mora pitch and phrase breaks, never on waveforms.
from pathlib import Path
import numpy as np, random, torch, torch.nn as nn, torch.nn.functional as F
import hashlib, json, math
random.seed(533);torch.manual_seed(533)
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
def split(data):
    rows=[];c=0
    for x in bytes.fromhex(data):
        y=x//4
        if y<8:
            if rows and y in [3,5]:rows[-1][2]=1
            if y>=5 and rows:
                yield rows
                rows=[]
        elif y<18 or y in [35,36]:
            v=(y-8)%5+1 if y<18 else y-29
            rows.append([8*c+v,(x%4)-1,0])
            c=0
        else:c=y
    if rows:yield rows
seq={}
for p in sorted(Path('.').glob('teacher?.txt')):
    for line in p.read_text().splitlines():
        for w in split(line):
            if 2<=len(w)<=36:
                w[-1][2]=0
                seq[tuple(r[0] for r in w)]=w
rows=list(seq.values());random.shuffle(rows)
data=np.zeros((len(rows),36,3),np.int64)
for i,w in enumerate(rows):data[i,:len(w)]=w
a=torch.tensor(data,device='cuda')
train=a[1000:];val=a[:1000]
print('segments',len(train),len(val),flush=True)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(432,64,padding_idx=0)
        self.layers=nn.ModuleList([nn.Conv1d(64,64,3,padding=d,dilation=d) for d in [1,1,2,3,1]])
        self.out=nn.Conv1d(64,5,1)
    def forward(self,a):
        m=(a!=0).float().unsqueeze(1)
        x=self.emb(a).transpose(1,2)
        for layer in self.layers:x=F.relu(layer(x))*m
        return self.out(x).transpose(1,2)
net=Net().cuda()
steps=7500;opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,.002,steps,pct_start=.09)
best=-1
for step in range(steps):
    b=train[torch.randint(0,len(train),(96,),device='cuda')]
    x=b[:,:,0];y=net(x).reshape(-1,5);b=b.view(-1,3)
    loss=((F.cross_entropy(y[:,:3],b[:,1],reduction='none')+.9*F.cross_entropy(y[:,3:],b[:,2],reduction='none'))*(b[:,0]!=0)).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
    if (step+1)%250==0:
        with torch.no_grad():
            y=net(val[:,:,0]);m=(val[:,:,0]!=0);p=y[:,:,:3].argmax(-1)==val[:,:,1];t=y[:,:,3:].argmax(-1)==val[:,:,2]
            acc=float(p[m].float().mean());ba=float(t[m].float().mean())
            print(step+1,round(acc,5),round(ba,5),flush=True)
            if acc+ba>best:
                best=acc+ba;torch.save(net.state_dict(),'net.pt')
                out=bytearray(net.emb.weight.cpu().numpy().astype('<f4').tobytes())
                for layer in list(net.layers)+[net.out]:
                    w=layer.weight.permute(0,2,1).reshape(layer.out_channels,-1).cpu().numpy()
                    scale=np.maximum(np.max(np.abs(w),1),1e-8)/127
                    q=np.rint(w/scale[:,None]).astype('i1')
                    out.extend(q.tobytes());out.extend(scale.astype('<f4').tobytes());out.extend(layer.bias.cpu().numpy().astype('<f4').tobytes())
                Path('lex.bin').write_bytes(out);Path('best.txt').write_text(f'{step+1} {acc} {ba}\n')
print('size',len(out))
