// SPDX-License-Identifier: Apache-2.0
// Run with the same Playwright setup as studio-test.cjs. Only synthetic input.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const root=process.argv[2]||'http://127.0.0.1:8047/lab/'
async function main(){
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',
  args:['--enable-unsafe-swiftshader','--mute-audio','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream']})
 try{
  const p=await browser.newPage({viewport:{width:390,height:820}})
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  await p.goto(root+'#mic')
  await p.waitForSelector('#autoStop:checked')
  const test=await p.evaluate(async()=>{
   const m=await WebAssembly.compile(await (await fetch('assets/vad.wasm')).arrayBuffer())
   const w=new Worker('render.mjs',{type:'module'})
   const {samples,rate}=await new Promise((ok,fail)=>{
    w.onmessage=({data})=>data.error?fail(Error(data.error)):ok(data)
    w.postMessage({id:'kome',text:'お腹が空きました'})
   })
   w.terminate()
   const offline=new OfflineAudioContext(1,Math.ceil(samples.length*16000/rate),16000)
   const source=offline.createBufferSource()
   source.buffer=offline.createBuffer(1,samples.length,rate)
   source.buffer.copyToChannel(samples,0);source.connect(offline.destination);source.start()
   const phrase=(await offline.startRendering()).getChannelData(0)
   function detect(amp,lead,gap,voice){
    const v=new WebAssembly.Instance(m).exports
    v._initialize()
    const frame=new Int16Array(v.memory.buffer,v.init(),320)
    let seed=142
    for(let k=0;k<600;k++){
     for(let i=0;i<320;i++){
      const t=k*320+i-lead*320
      const x=t<9600?phrase[t]:t<9600+gap*320?0:phrase[t-gap*320]
      const noise=((seed=seed*16807%2147483647)/1073741824-1)*amp
      frame[i]=Math.max(-32767,Math.min(32767,noise+(voice&&x?x*32767:0)))
     }
     const r=v.push()
     if(r<0)throw Error('VAD failed')
     if(r===2)return [v.first()/320,v.last()/320,k+1]
    }
    return null
   }
   navigator.mediaDevices.getUserMedia=async()=>{
    window.captures=(window.captures||0)+1
    const ctx=new AudioContext(),dest=ctx.createMediaStreamDestination()
    const src=ctx.createBufferSource()
    src.buffer=ctx.createBuffer(1,samples.length,rate)
    src.buffer.copyToChannel(samples,0)
    src.connect(dest);src.start(ctx.currentTime+.45)
    window.testMic=dest.stream
    return dest.stream
   }
   return {
    quiet:[0,40,240,800,3200].map(n=>detect(n,0,0,false)),
    turn:detect(0,0,0,true),paused:detect(0,235,46,true),
    noisy:detect(400,180,0,true),duration:phrase.length/320
   }
  })
  console.log(test)
  assert(test.quiet.every(x=>x===null))
  for(const [key,lead,gap] of [['turn',0,0],['paused',235,46],['noisy',180,0]]){
   const [first,last,stop]=test[key]
   assert(first<=lead&&last>=lead+test.duration+gap-4&&last<=stop&&stop<lead+test.duration+gap+100,key)
  }
  await p.click('#record')
  await p.waitForSelector('#record.active')
  await p.waitForSelector('#a12 .answer:visible',{timeout:10000})
  assert.match(await p.innerText('#a12 .answer'),/おなかがすきました/)
  assert.equal(await p.evaluate(()=>testMic.active),false)
  // Recording on a model row must never just process an older clip.
  await p.waitForSelector('#aralomi .answer:visible')
  await p.click('[data-record="6"]')
  await p.waitForSelector('#a6.recording .rowStatus:visible')
  await p.waitForSelector('#record.active')
  await p.waitForTimeout(550)
  assert.equal(await p.evaluate(()=>testMic.active),true)
  assert.equal(await p.evaluate(()=>window.captures),2)
  assert.equal(await p.isDisabled('[data-record="12"]'),true)
  if(process.env.SHOTS)await p.screenshot({path:process.env.SHOTS+'/listening.jpg'})
  await p.waitForSelector('#a6 .answer:visible',{timeout:10000})
  assert.equal(await p.evaluate(()=>testMic.active),false)
  assert.equal(await p.locator('.answer:visible').count(),1)
  await p.click('#a12 .m')
  await p.waitForSelector('#a12 .answer:visible')
  assert.equal(await p.evaluate(()=>window.captures),2)
  assert.equal(await p.locator('.answer:visible').count(),2)
  await p.click('#delete')
  await p.click('[data-record="ralomi"]')
  await p.waitForSelector('#record.active')
  await p.waitForTimeout(1200)
  await p.click('[data-record="ralomi"]')
  await p.waitForSelector('#aralomi .answer:visible')
  assert.equal(await p.evaluate(()=>testMic.active),false)
  assert.equal(await p.locator('.answer:visible').count(),1)
  for(const width of [320,390,768,960,1440]){
   await p.setViewportSize({width,height:820})
   assert(await p.evaluate(()=>Array.from(document.querySelectorAll('.listenRow')).every(el=>{
    const mic=el.querySelector('.rowMic').getBoundingClientRect()
    return mic.width>=40&&mic.height>=40&&mic.left>=el.querySelector('.rankValue').getBoundingClientRect().right-1
   })),String(width))
  }
  await p.click('#delete')
  await p.click('#recognizers .plotBtn')
  await p.selectOption('#point','9')
  await p.click('#tryPoint')
  await p.waitForSelector('#a9.recording')
  await p.click('#listenTab')
  await p.waitForFunction(()=>!testMic.active)
  await p.click('#hearTab')
  await p.uncheck('#autoStop')
  await p.click('#record');await p.waitForSelector('#record.active')
  await p.waitForTimeout(3850)
  assert.equal(await p.evaluate(()=>testMic.active),true)
  await p.click('#listenTab')
  assert.equal(await p.evaluate(()=>testMic.active),false)
  await p.click('#hearTab')
  await p.evaluate(()=>{navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('denied','NotAllowedError')}})
  await p.click('#record')
  await p.waitForSelector('#error:visible')
  assert.match(await p.innerText('#error'),/許可/)
  assert.deepEqual(errors,[])
  console.log('PASS',root)
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
