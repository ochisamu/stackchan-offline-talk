// SPDX-License-Identifier: Apache-2.0
// Test fixture only. Hold the initialized runner, not the input/output, across GC.
import {prepare,sampleRate} from '../render.mjs'
import {ASR,TTS,median} from '../core.mjs'
let runner
self.onmessage=async({data:{id,kana,pcm}})=>{
 try{
  runner=await prepare(id)
  const native=ASR[id]||TTS[id]
  function once(){
   const t=performance.now()
   const result=runner(ASR[id]?pcm:kana)
   const ms=native?result.ms:performance.now()-t
   const duration=ASR[id]?pcm.length/16:1000*(native?result.value:result).length/sampleRate(id)
   if(!duration)throw Error('empty output')
   return {ms,duration}
  }
  once()
  const trials=[once(),once(),once()]
  postMessage({ms:median(trials.map(x=>x.ms)),duration:trials[2].duration})
 }catch(e){postMessage({error:String(e)})}
}
// Retain a reachable function and release each temporary result.
self.postMessage('ready')
