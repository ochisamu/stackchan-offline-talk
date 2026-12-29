// SPDX-License-Identifier: Apache-2.0
import make from './voice.mjs'
let m,id=0,phase='off',pos=0,offset,preview='',previewEnd=0,previewMs=0,mode='device',started=false
const tick=()=>performance.now()
const send=(type,data={})=>self.postMessage({type,id,...data})
const call=/^(?:ねえ|ねー|おーい)?すたっ?くち[ゃや][ーあ]?ん/
let pending=[],lead=[],remaining=0,route=''
async function init(){
 try{
  let bytes=0
  const assets=['model.bin','asr.bin','mio.bin','833000.bin','dialogue.bin','wake.bin']
  const [mod,files]=await Promise.all([make(),Promise.all(assets.map(async name=>{
   const res=await fetch(new URL('../'+name,import.meta.url))
   if(!res.ok)throw Error(name+' '+res.status)
   const file=new Uint8Array(await res.arrayBuffer())
   send('progress',{n:bytes+=file.byteLength});return [name==='mio.bin'?'210000.bin':name,file]
  }))])
  for(const [name,file] of files)mod.FS.writeFile(name,file)
  const result=mod._init()
  if(result)throw Error('init '+result)
  for(const [name] of files)mod.FS.unlink(name)
  m=mod;offset=m._samples()/4
  send('ready')
 }catch(e){send('fatal',{message:String(e)})}
}
init()
function begin(next){
 phase=next;pos=0;started=false;previewEnd=0;preview='';pending=[];lead=[];remaining=0
 if(next==='wake')m._reset_wake()
 else if(!m._reset_vad())throw Error('vad')
}
function standby(pcm){
 // Keep a rolling history even when the previous review was inconclusive.
 if(pos>=12*16000){
  const shift=8*16000
  m.HEAPF32.copyWithin(offset,offset+shift,offset+pos)
  pos-=shift;for(const p of pending){p.start-=shift;p.end-=shift}
 }
 m.HEAPF32.set(pcm,offset+pos)
 let hit=m._scan(pos)
 pos+=320
 if(hit<0){
  if(pending.length===2)pending.shift()
  pending.push({start:pos+hit*1280,end:pos})
  hit=0
 }
 // The three-rate check gets two extra 80 ms blocks before escalation.
 // The device runs ASR in parallel. Here it runs in this worker, off the UI.
 const p=pending[0]
 let layer=0
 if(!hit&&p&&pos-p.end>=2560){
  pending.shift()
  layer=m._review(p.start,p.end)
 }
 if(!hit&&!layer)return
 route=layer?'再判定 '+layer+'層':hit===2?'話速確認':'専用モデル'
 const keep=layer||hit===2?16:72
 const history=m.HEAPF32.slice(offset+Math.max(0,pos-keep*320),offset+pos)
 begin('join')
 for(let j=0;j<history.length;j+=320)lead.push(history.subarray(j,j+320))
 remaining=16
 send('wake',{route})
}
function join(pcm){
 lead.push(pcm)
 if(--remaining)return
 // Same 140 ms quiet-boundary test as the K151 handoff. Without a gap,
 // preserve the name and the entire following phrase for one ASR pass.
 const e=lead.map(x=>{
  let sum=0
  for(let i=1;i<x.length;i++)sum+=(x[i]-x[i-1])**2
  return sum
 })
 const floor=Math.max(Math.min(...e)*3.2,Math.max(...e)*.002)
 let run=0,cut=0
 for(let i=Math.max(0,e.length-26);i<e.length;i++){
  run=e[i]<=floor?run+1:0
  if(run>=7){cut=i-4;break}
 }
 const frames=lead.slice(cut)
 begin('listen')
 for(const x of frames)if(phase==='listen')listen(x)
}
function listen(pcm){
 m.HEAPF32.set(pcm,offset+pos)
 const val=m._listen(pos)
 pos+=320
 if(val<0||val>=40)throw Error('VAD')
 if((val&1)&&!started){started=true;send('speech')}
 if(val>=10&&val<20){phase='off';send('timeout');return}
 // A tentative transcript never commits a turn. If the speaker resumes,
 // clear it before recomputing with all the original audio.
 if(previewEnd&&previewEnd!==m._last()){
  previewEnd=0;preview='';send('partial',{q:''})
 }
 if(val<20&&(!(val&2)||previewEnd===m._last()))return
 const end=m._last()
 if(end!==previewEnd){
  const t=tick()
  preview=m.UTF8ToString(m._decode_turn())
  previewMs=Math.round(tick()-t);previewEnd=end
  if(val<20&&preview)send('partial',{q:preview.replace(call,'')})
 }
 if(val>=20){
  const q=preview.replace(call,'')
  if(preview&&!q){begin('listen');send('wake',{route})}
  else if(q)finish(q,previewMs)
  else{phase='off';send('timeout')}
 }
}
function finish(q,asr){
 phase='off'
 send('heard',{q,asr})
 let t=tick()
 const answer=m.ccall('reply','string',['string'],[q])
 const lm=Math.round(tick()-t)
 if(!answer){send('invalid');return}
 speak(q,answer,asr,lm,false)
}
function speak(q,answer,asr,lm,replay){
 let at=0,first=0
 const t=tick()
 // Export only committed PCM. The synthesizer reuses its scratch buffers.
 m.pcm=(ptr,n,total)=>{
  if(n<=at||n>total)return
  if(!at)first=Math.round(tick()-t)
  const buffer=m.HEAP16.slice(ptr/2+at,ptr/2+n).buffer
  self.postMessage({id,type:'pcm',replay,buffer,answer,q,asr,lm,mode,at,total,first},[buffer])
  at=n
 }
 let count
 try{count=m.ccall('say','number',['string'],[answer])}finally{m.pcm=null}
 const tts=Math.round(tick()-t)
 if(count<=0||at!==count){send('invalid',{answer});return}
 if(!replay)send('stats',{asr,lm,tts,first,ms:Math.round(count/24),route})
}
self.onmessage=({data:d})=>{
 if(!m)return
 try{
  if(d.cmd==='frame'){
   if(d.id!==id||d.pcm.length!==320)return
   if(phase==='wake')standby(d.pcm)
   else if(phase==='join')join(d.pcm)
   else if(phase==='listen')listen(d.pcm)
   return
  }
  if(d.cmd==='forget'){m._forget();return}
  id=d.id;mode=d.mode;phase='off';route='';pending=[];lead=[]
  if(d.cmd==='text')finish(d.q,null)
  else if(d.cmd==='repeat')speak(d.q.q,d.q.a,null,0,true)
  else if(d.cmd==='wake'||d.cmd==='listen')begin(d.cmd)
 }catch(e){phase='off';send('error',{message:String(e)})}
}
