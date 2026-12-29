// SPDX-License-Identifier: Apache-2.0
import make from './voice.mjs'
let m,id=0,phase='off',pos=0,offset,preview='',previewEnd=0,previewMs=0,mode='device',started=false
const tick=()=>performance.now()
function send(type,data={}){self.postMessage({type,id,...data})}
async function init(){
 try{
  let n=0
  const assets=['model.bin','asr.bin','210000.bin','833000.bin','9b0000.bin']
  const [mod,files]=await Promise.all([make(),Promise.all(assets.map(async name=>{
   const res=await fetch(new URL('./models/'+name,import.meta.url))
   if(!res.ok)throw Error(name+' '+res.status)
   const bytes=new Uint8Array(await res.arrayBuffer())
   send('progress',{n:n+=bytes.byteLength});return [name,bytes]
  }))])
  for(let [name,bytes] of files) mod.FS.writeFile(name,bytes)
  const result=mod._init()
  if(result)throw Error('init '+result)
  for(let name of assets)mod.FS.unlink(name)
  m=mod;offset=m._samples()/4
  send('ready')
 }catch(e){send('fatal',{message:String(e)})}
}
init()
function begin(next){
 phase=next;pos=0;started=false;previewEnd=0;preview=''
 if(!m._reset_vad())throw Error('vad')
}
const call=/^(?:ねえ|ねー|おーい)?すたっ?くちゃ[んン]/
function recognize(){
 let end=m._last()
 if(end!==previewEnd){
  let t=tick()
  preview=m.UTF8ToString(m._recognize(m._first(),end))
  previewMs=Math.round(tick()-t)
  previewEnd=end
 }
 return preview
}
function processFrame(pcm){
 if(phase==='off')return
 m.HEAPF32.set(pcm,offset+pos)
 const val=m._listen(pos)
 pos+=320
 if(val<0||val>=40)throw Error('VAD')
 if(val%2&&!started){started=true;if(phase==='listen')send('speech')}
 if(val>=10&&val<20){
  if(phase==='wake')begin('wake')
  else{phase='off';send('timeout')}
  return
 }
 // At 280 ms of quiet, recognize once. Continue recording through the
 // normal deadline. Reuse the result only while the endpoint is unchanged.
 if(val<20&&(!(val&2)||previewEnd===m._last()))return
 const text=recognize()
 if(phase==='wake'){
  if(call.test(text)){
   const q=text.replace(call,'')
   if(!q){begin('listen');send('wake');return}
   if(val>=20){finish(q,previewMs);return}
  }
  if(val>=20)begin('wake')
 }else if(val>=20){
  let q=text.replace(call,'')
  if(text&&!q){begin('listen');send('wake')}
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
 t=tick()
 const count=m.ccall('say','number',['string'],[answer])
 const tts=Math.round(tick()-t)
 if(count<=0){send('invalid',{answer});return}
 const start=m._audio()/2
 const buffer=m.HEAP16.slice(start,start+count).buffer
 self.postMessage({id,type:'voice',buffer,q,answer,asr,lm,tts,ms:Math.round(count/24),mode},[buffer])
}
self.onmessage=({data:d})=>{
 if(!m)return
 try{
  if(d.cmd==='frame'){
   if(d.id===id&&d.pcm.length===320)processFrame(d.pcm)
   return
  }
  id=d.id;mode=d.mode;phase='off'
  if(d.cmd==='text')finish(d.q,null)
  else if(d.cmd==='wake'||d.cmd==='listen')begin(d.cmd)
 }catch(e){phase='off';send('error',{message:String(e)})}
}
