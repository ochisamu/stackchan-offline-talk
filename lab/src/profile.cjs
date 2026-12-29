// SPDX-License-Identifier: Apache-2.0
// Offline reference generation. Chrome DevTools Protocol is used only in this script.
const fs=require('node:fs')
const assert=require('node:assert/strict')
const {chromium}=require('playwright')
const url=process.argv[2]||'http://127.0.0.1:8047/lab/'
const kana='きょうわいいてんきだね'
const median=xs=>xs.sort((a,b)=>a-b)[1]
async function profile(page){
 const c=await page.context().newCDPSession(page)
 const sessions=new Map()
 let current,serial=0
 c.on('Target.attachedToTarget',m=>{if(m.targetInfo.type==='worker')current=m.sessionId})
 c.on('Target.receivedMessageFromTarget',({message})=>{
  const m=JSON.parse(message)
  if(!sessions.has(m.id))return
  const {ok,fail}=sessions.get(m.id)
  sessions.delete(m.id)
  if(m.error)fail(Error(m.error.message))
  else ok(m.result)
 })
 await c.send('Target.setAutoAttach',{autoAttach:true,waitForDebuggerOnStart:false,flatten:false})
 function send(method,params={}){
  return new Promise((ok,fail)=>{
   const id=++serial
   sessions.set(id,{ok,fail})
   c.send('Target.sendMessageToTarget',{sessionId:current,message:JSON.stringify({id,method,params})}).catch(fail)
  })
 }
 async function usage(){
  await send('HeapProfiler.collectGarbage')
  await send('HeapProfiler.collectGarbage')
  const {usedSize,backingStorageSize}=await send('Runtime.getHeapUsage')
  assert(Number.isFinite(backingStorageSize))
  return {usedSize,backingStorageSize}
 }
 const results={}
 const ids=await page.evaluate(async kana=>{
  const {voices}=await import('./catalog.mjs')
  const {ASR,resample}=await import('./core.mjs')
  const samples=await new Promise((ok,fail)=>{
   const w=new Worker('./render.mjs',{type:'module'})
   w.onmessage=({data:r})=>{w.terminate();r.error?fail(Error(r.error)):ok(r.samples)}
   w.onerror=e=>fail(Error(e.message))
   w.postMessage({id:'kome',text:kana})
  })
  window.pcm=resample(Float32Array.from(samples,n=>n*32768))
  return [...voices.map(v=>v.id),...Object.keys(ASR)]
 },kana)
 for(const id of ids){
  const trials=[]
  for(let i=0;i<3;i++){
   current=null
   await page.evaluate(()=>new Promise((ok,fail)=>{
    const w=window.probe=new Worker('./src/profile-worker.mjs',{type:'module'})
    w.onerror=e=>fail(Error(e.message))
    w.onmessage=({data})=>data==='ready'?ok():fail(Error(data))
   }))
   assert(current)
   const base=await usage()
   const value=await page.evaluate(({id,kana})=>new Promise((ok,fail)=>{
    probe.onmessage=({data:r})=>r.error?fail(Error(r.error)):ok(r)
    probe.onerror=e=>fail(Error(e.message))
    probe.postMessage({id,kana,pcm:window.pcm})
   }),{id,kana})
   const end=await usage()
   await page.evaluate(()=>{probe.terminate();delete window.probe})
   const js=end.usedSize-base.usedSize,buffers=end.backingStorageSize-base.backingStorageSize
   trials.push({ms:+value.ms.toFixed(3),duration:+value.duration.toFixed(3),js,buffers})
  }
  const ms=median(trials.map(t=>t.ms)),memory=median(trials.map(t=>t.js+t.buffers))
  const rtf=+median(trials.map(t=>t.ms/t.duration)).toFixed(5)
  console.log(id,ms,rtf,memory,trials.map(t=>t.buffers))
  assert(memory>0&&ms>0&&rtf>0)
  results[id]={ms,rtf,memory,trials}
 }
 return results
}
async function main(){
 const b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome'})
 try{
  const page=await b.newPage()
  await page.goto(new URL('conditions.html',url).href)
  const results=await profile(page)
  const data={version:b.version(),arch:process.platform+' '+process.arch,kana,results}
  fs.writeFileSync(process.argv[3]||'profiles.json',JSON.stringify(data,null,1)+'\n')
 }finally{await b.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
