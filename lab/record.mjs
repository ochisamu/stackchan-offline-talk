// SPDX-License-Identifier: Apache-2.0
// One capture path for both lab views. The detector sees exactly the same
// 16 kHz frames as the recognizers. Files and synthesized samples bypass it.
let modulePromise
const processors=new WeakMap()
async function detector(ctx){
 if(!ctx.audioWorklet)throw Error('AudioWorklet unavailable')
 if(!processors.has(ctx)){
  const url=new URL('../demo/r113/room2/mic.js',import.meta.url)
  processors.set(ctx,ctx.audioWorklet.addModule(url).catch(e=>{processors.delete(ctx);throw e}))
 }
 modulePromise??=fetch(new URL('assets/vad.wasm',import.meta.url)).then(async res=>{
  if(!res.ok)throw Error('VAD unavailable')
  return WebAssembly.compile(await res.arrayBuffer())
 }).catch(e=>{modulePromise=null;throw e})
 const [wasm]=await Promise.all([modulePromise,processors.get(ctx)])
 const vad=new WebAssembly.Instance(wasm).exports
 vad._initialize()
 const ptr=vad.init()
 if(!ptr)throw Error('VAD unavailable')
 const frame=new Int16Array(vad.memory.buffer,ptr,320)
 return {vad,frame}
}

// Cancelling while the permission prompt is open must invalidate late grants.
export function record(ctx,{automatic,status,ready,complete}){
 let stream,source,node,legacy,timer,closed=false
 let samples,used=0,started=false
 const release=()=>{
  closed=true
  clearInterval(timer)
  source?.disconnect()
  if(node){node.port.onmessage=null;node.disconnect()}
  stream?.getTracks().forEach(t=>t.stop())
 }
 function stop(discard=false,err=null){
  if(closed)return
  if(legacy){
   if(discard||err)legacy.onstop=null
   if(legacy.state!=='inactive')legacy.stop()
  }
  release()
  if(discard)return
  if(err)return complete({err})
  if(legacy)return
  if(used<2400)return complete({err:'声をもう少し長く録音してください。'})
  complete({pcm:samples.slice(0,used)})
 }
 function fallback(){
  if(!window.MediaRecorder)throw Error('録音できません。音声ファイルを選んでください。')
  const chunks=[]
  legacy=new MediaRecorder(stream)
  legacy.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
  legacy.onerror=()=>stop(false,'録音に失敗しました。')
  legacy.onstop=()=>{
   if(!closed)release()
   complete({file:new Blob(chunks,{type:legacy.mimeType})})
  }
  legacy.start()
  const begin=performance.now()
  timer=setInterval(()=>{
   const s=(performance.now()-begin)/1000
   status('手動停止　'+s.toFixed(1)+' 秒')
   if(s>=11.4)stop()
  },100)
 }
 async function start(){
  if(!navigator.mediaDevices?.getUserMedia)throw Error('録音できない環境です。音声ファイルを選んでください。')
  const setup=automatic?detector(ctx).catch(()=>null):null
  stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}})
  if(closed){release();return}
  stream.getAudioTracks()[0].onended=()=>stop(false,'マイクの接続が切れました。')
  source=ctx.createMediaStreamSource(stream)
  const det=await setup
  if(closed)return
  const meter=ctx.createAnalyser()
  meter.fftSize=256;source.connect(meter)
  if(!det){
   fallback()
   ready(meter,false)
   return
  }
  const {vad,frame}=det
  samples=new Float32Array(16000*12)
  node=new AudioWorkletNode(ctx,'stack-mic',{outputChannelCount:[1]})
  node.onprocessorerror=()=>stop(false,'マイク入力を取得できませんでした。')
  const begin=performance.now()
  function limit(){
   stop(false,started?null:'声を検出できませんでした。マイクの入力や自動停止の設定を確認してください。')
  }
  node.port.onmessage=({data})=>{
   if(closed)return
   samples.set(data,used);used+=data.length
   for(let i=0;i<frame.length;i++)frame[i]=Math.max(-32767,Math.min(32767,data[i]*32767))
   const result=vad.push()
   if(result<0)return stop(false,'声を検出できませんでした。自動停止をオフにして試してください。')
   started=result>0
   if(result===2){
    // Keep the detector's 800 ms lead and 280 ms tail, including all
    // pauses between words. Never compact or re-encode the utterance.
    const pcm=samples.slice(vad.first(),Math.min(used,vad.last()))
    release()
    complete({pcm})
   }else if(used>=samples.length)limit()
  }
  source.connect(node);node.connect(ctx.destination)
  timer=setInterval(()=>{
   status((started?'発話中':'声を待っています')+'　'+(used/16000).toFixed(1)+' 秒')
   if(performance.now()-begin>12500)limit()
  },100)
  ready(meter,true)
 }
 start().catch(e=>{
  if(!closed)stop(false,e.name==='NotAllowedError'?'サイト設定でマイクを許可して、もう一度お試しください。':e.message)
 })
 return stop
}
