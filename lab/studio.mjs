// SPDX-License-Identifier: Apache-2.0
import {record} from './record.mjs'
import {ASR,edit,normalize} from './core.mjs'
import {voices,lookup,bytes,phrases} from './catalog.mjs'
import {icon} from './marks.mjs'
import {ranking,ordered,mib,unitTime} from './ranking.mjs?edition=1'
import {referenceButton,markAdaptation} from './references.mjs?edition=1'
import {release} from './releases.mjs'
import {showPlot} from './plot.mjs?edition=1'

const $=name=>document.getElementById(name)
const nodes=(q,r=document)=>[...r.querySelectorAll(q)]
for(const i of nodes('[data-i]'))i.innerHTML=icon(i.dataset.i)
const profiles=['12','ralomi','9','6','4','49','46']
const params=new URLSearchParams(location.search)
let current=lookup(params.get('voice'))||voices[0]
let reference,queue=[]
let context,source,scene,night=false,mode='idle',job=0,task,asr=false,clip,input,sequence=false
let recorder,meter,runId,results={},autoTimer,micId
const idle='スタンバイ'
const coef=()=>context?context.currentTime:0
const error=message=>{$('error').hidden=!message;$('error').textContent=message||''}
const isCancel=e=>e.name==='AbortError'
const cancelError=()=>new DOMException('中止','AbortError')
// Only the v4 voice has these output conditions. Keep this acknowledgement
// in memory and guard every route, including direct links and measurements.
let understood=false,afterTerms
function showTerms(action,bench=false){
 $('sanoBack').textContent=bench?'ほかの16種だけ測る':'閉じる'
 const dialog=$('sanoTerms')
 afterTerms=action
 dialog.showModal()
 dialog.scrollTop=0
}
function closeTerms(){
 $('sanoTerms').close();afterTerms=null
 if(sequence)stop()
}
$('sanoBack').onclick=()=>{
 closeTerms()
 if($('sheet').open)measure(voices.filter(v=>v.id!=='sano'))
}
$('sanoTerms').oncancel=()=>{afterTerms=null;if(sequence)stop()}
$('sanoGo').onclick=()=>{
 const next=afterTerms
 understood=true;afterTerms=null
 $('sanoTerms').close()
 next?.()
}
const isSano=()=>asr?!!input?.sano:current.id==='sano'
const miniCredit=$('sanoCredit').cloneNode(true)
miniCredit.id='miniCredit'
$('mini').append(miniCredit)
function audio(){
 context??=new AudioContext()
 if(context.state==='suspended'||context.state==='interrupted')context.resume().catch(()=>{})
 return context
}
function request(data){
 const w=new Worker('./render.mjs',{type:'module'})
 return new Promise((ok,fail)=>{
  task=()=>fail(cancelError())
  w.onerror=()=>fail(Error('モデルを開けませんでした。もう一度お試しください。'))
  w.onmessage=({data:r})=>r.error?fail(Error(r.error)):ok(r)
  w.postMessage(data)
 }).finally(()=>{w.terminate()})
}
function stop(){
 ++job
 task?.();task=null
 clearTimeout(autoTimer)
 if(source){source.onended=null;source.stop();source.disconnect();source=null}
 if(recorder)endRecord(true)
 runId=null
 sequence=false
 $('auto').setAttribute('aria-pressed','false')
 $('auto').querySelector('span').textContent='順番に聴く'
 asrRank.playing(null,false)
 $('runAsr').innerHTML=icon('chart')+'一括認識'
 error()
 state('idle',idle)
}
function fail(e){
 if(!isCancel(e)){stop();error(e.message||String(e));state('idle','もう一度試してね');if(!$('mini').hidden)$('shortState').textContent=$('error').textContent}
}
function compact(){
 const show=window.innerWidth<=900&&$('screen').getBoundingClientRect().bottom<0
 $('mini').hidden=!show
 $('smallNext').hidden=asr
 $('smallPlay').disabled=$('play').disabled
 $('peek').hidden=$('room').hidden
}
window.addEventListener('scroll',compact,{passive:true})
window.addEventListener('resize',compact)
$('return').onclick=()=>window.scrollTo({top:0,behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'instant':'smooth'})
$('smallPlay').onclick=toggle
$('smallNext').onclick=()=>$('next').click()
function state(key,text){
 mode=key
 $('state').textContent=text
 $('screen').dataset.mode=key
 $('play').innerHTML=icon(key==='idle'?'play':'stop')
 $('play').setAttribute('aria-label',key==='idle'?'再生':'停止')
 voiceRank.playing(current.id,key!=='idle'&&!asr)
 $('conditions').hidden=current.icon!=='koyori'
 $('title').textContent=asr?(micId?$('a'+micId).querySelector('strong').textContent+' で録音':input?.name||'声を聞かせてね'):current.name
 const details=asr?[micId?'マイク入力':input?'音声認識用 · 16 kHz':'録音またはファイルを選択']:[current.speaker,'音響データ '+bytes(current.bytes)]
 if(!asr&&clip)details.push('合成 '+unitTime(clip.ms))
 $('spec').replaceChildren(...details.map(label=>{
  const part=document.createElement('span')
  part.textContent=label
  return part
 }))
 markAdaptation($('spec'),asr?micId:current.id)
 $('play').disabled=asr&&!input&&key==='idle'
 $('timer').textContent=micId?'':duration().toFixed(2)+' s'
 $('sanoCredit').hidden=miniCredit.hidden=!isSano()
 $('shortName').textContent=$('title').textContent
 markAdaptation($('shortName'),asr?micId:current.id)
 $('shortState').textContent=text===idle?details.join(' · '):text
 if(recorder&&key==='listen')$('play').setAttribute('aria-label','停止して認識')
 $('smallPlay').setAttribute('aria-label',$('play').getAttribute('aria-label'))
 $('smallPlay').innerHTML=icon(key==='idle'?'play':'stop')
 compact()
 paintWave(0)
}
const activeClip=()=>asr?(micId?null:input):clip
const duration=()=>{const x=activeClip();return x?x.samples.length/x.rate:0}
function paintWave(p){
 const x=activeClip(),c=$('wave'),w=c.clientWidth,h=c.clientHeight
 if(!w||!h)return
 const d=Math.min(devicePixelRatio,2)
 if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d)}
 const ctx=c.getContext('2d');ctx.setTransform(d,0,0,d,0,0);ctx.clearRect(0,0,w,h)
 const n=Math.floor(w/5)
 if(x&&x.peaks?.length!==n){
  x.peaks=Array.from({length:n},(_,j)=>{
   let a=0
   for(let i=Math.floor(j*x.samples.length/n);i<Math.floor((j+1)*x.samples.length/n);i++)a=Math.max(a,Math.abs(x.samples[i]))
   return Math.min(1,Math.sqrt(a*(x.gain||1))*1.18)
  })
 }
 for(let j=0;j<n;j++){
  const ht=x?Math.max(3,(h-2)*x.peaks[j]):3
  ctx.fillStyle=j/n<p?'#e36138':x?'#638e81':'#c3d1c9'
  ctx.beginPath();ctx.roundRect(j*5,(h-ht)/2,3,ht,1.5);ctx.fill()
 }
}
function start(x,token,then){
 if(token!==job)return
 const c=audio(),node=c.createBufferSource(),b=c.createBuffer(1,x.samples.length,x.rate)
 b.copyToChannel(x.samples,0)
 node.buffer=b
 const gain=c.createGain()
 gain.gain.value=x.gain||1;node.connect(gain);gain.connect(c.destination)
 node.onended=()=>{
  gain.disconnect();node.disconnect()
  if(token!==job)return
  source=null
  state('idle',idle)
  then?.()
 }
 source=node;node.at=c.currentTime;node.start()
 if(!isSano())scene?.express(x.kana||'')
 state('talk',sequence?(queue.indexOf(current)+1)+' / '+queue.length+'　再生中':'再生中')
}
function choose(v){
 current=v
 if(clip?.id!==v.id)clip=null
 updateLink()
}
async function speak(id=current.id,chain=false){
 if(asr)return
 const text=$('line').value.trim()
 if(!text){error('読み上げる文章を入力してください。');$('line').focus();return}
 if(id==='sano'&&!understood){
  if(!chain)stop()
  showTerms(()=>speak(id,chain))
  return
 }
 if(!chain)stop()
 const token=job
 choose(lookup(id))
 try{
  audio()
  if(!clip||clip.text!==text){
   clip=null
   state('think','声をつくっています')
   const r=await request({id,text})
   if(token!==job)return
   clip={...r,id,text}
  }
  $('reading').textContent='読み　'+clip.kana
  start(clip,token,()=>{
   if(sequence){
    const next=queue[queue.indexOf(current)+1]
    if(next)autoTimer=setTimeout(()=>speak(next.id,true),300)
    else stop()
   }
  })
 }catch(e){
  if(token!==job||isCancel(e))return
  if(chain){
   const next=queue[queue.indexOf(current)+1]
   if(next){state('idle',current.name+' をスキップ');autoTimer=setTimeout(()=>speak(next.id,true),900);return}
  }
  fail(e)
 }
}
function toggle(){
 if(recorder){endRecord(!meter);return}
 if(mode!=='idle'||sequence){stop();if(asr)drawResults();return}
 if(!asr)speak()
 else if(input)start(input,job)
}
function updateLink(){
 const query=new URLSearchParams({voice:current.id})
 const rank=asr?asrRank:voiceRank
 if(rank.metric!=='date')query.set('sort',rank.metric)
 if(rank.desc!==(rank.metric==='date'))query.set('reverse','1')
 history.replaceState(null,'','?'+query+(asr?'#mic':''))
}
function afterSort(){
 if(sequence)stop()
 updateLink()
}
function playVoice(id){
 if(current.id===id&&mode!=='idle')stop()
 else speak(id)
}
const micStart=location.hash==='#mic'
const initial=params.get('sort')
const reverse=params.get('reverse')==='1'
const voiceRank=ranking({initial:!micStart&&initial,reverse:!micStart&&reverse,activate:playVoice,reorder:afterSort})
const asrRank=ranking({initial:micStart&&initial,reverse:micStart&&reverse,mic:true,recordWith:beginRecord,activate:id=>{
 if(runId===id){stop();drawResults()}else recognize([id])
},reorder:afterSort})
function graph(axis){
 const rank=asr?asrRank:voiceRank
 stop()
 if(asr)drawResults()
 showPlot(rank,asr,!!input,axis,id=>{
  if(!asr)return speak(id)
  if(input)return recognize([id])
  beginRecord(id)
  $('a'+id).scrollIntoView({block:'center'})
 })
}
for(const btn of nodes('.plotBtn'))btn.onclick=()=>graph()
async function loadReference(){
 const startJob=job
 try{
  const res=await fetch('./profiles.json')
  if(!res.ok)throw Error('profiles')
  const data=await res.json()
  if([...voices,...asrRank.items].some(v=>!data.results[v.id]?.memory))throw Error()
  reference=data.results
  for(const rank of [voiceRank,asrRank])rank.receive(reference)
  for(const btn of nodes('.plotBtn'))btn.disabled=false
  if($('sheet').open)chart()
 }catch{
  for(const rank of [voiceRank,asrRank])rank.unavailable()
  error('参考値を取得できません。再読み込みするとグラフを再試行できます。')
  return
 }
 if(job===startJob&&['ms','rtf','memory'].includes(params.get('plot')))graph(params.get('plot'))
}
$('play').onclick=toggle
for(const direction of ['prev','next'])$(direction).onclick=()=>{
 const list=voiceRank.order
 speak(list[(list.indexOf(current)+(direction==='prev'?-1:1)+list.length)%list.length].id)
}
$('sentenceForm').onsubmit=e=>{e.preventDefault();speak()}
$('line').oninput=()=>{
 stop();clip=null;voiceRank.update(null);state('idle',idle);$('reading').textContent='読みが違うときは、かなに書き換えてね。'
}
$('example').onclick=()=>{
 const line=$('line')
 line.value=phrases[(phrases.indexOf(line.value)+1)%phrases.length]
 line.oninput()
 speak()
}
$('auto').onclick=()=>{
 if(sequence){stop();return}
 stop()
 if(!$('line').value.trim()){error('文章を入力してください。');return}
 sequence=true
 $('auto').setAttribute('aria-pressed','true')
 $('auto').querySelector('span').textContent='連続再生を止める'
 queue=voiceRank.order
 speak(queue[0].id,true)
}
function nightLight(){
 night=!night
 scene?.lighting(night)
 $('lamp').innerHTML=icon(night?'sun':'moon')
}
$('lamp').onclick=nightLight
async function room(){
 try{
  const {room}=await import('./scene.mjs')
  scene=room($('room'),toggle,nightLight,()=>(asr?$('answer'):$('line')).focus())
  $('room').onwheel=null
  scene.lighting(night)
 }catch{ $('room').hidden=true;$('lamp').hidden=true;compact() }
 let last=0
 function frame(ms){
  requestAnimationFrame(frame)
  if(document.hidden||$('sheet').open||$('plot').open)return
  const active=!!source||!!meter
  if(ms-last<(active?28:75))return
  last=ms
  let volume=0
  if(source){
   const x=activeClip(),at=coef()-source.at
   if(x){
    const pos=Math.floor(at*x.rate)
    let level=0
    for(let i=Math.max(0,pos-340);i<Math.min(x.samples.length,pos+340);i+=4)level+=x.samples[i]**2
    volume=Math.min(1,Math.sqrt(level/170)*(x.gain||1)*5.2)
    paintWave(at/duration())
   }
  }
  if(meter){
   const buf=new Float32Array(128);meter.getFloatTimeDomainData(buf)
   volume=Math.min(1,8*Math.max(...buf.map(Math.abs)))
  }
  if(scene&&($('screen').getBoundingClientRect().bottom>0||!$('mini').hidden)){
   // Preview Tsukuyomi-chan as a guest voice. The device listens to the
   // synthesized samples, without lip-sync or opening the microphone.
   const action=mode==='talk'&&isSano()?'listen':mode
   scene.frame(ms/1000,action,volume,'',volume)
   if(!$('mini').hidden){
    const c=$('room'),g=$('peek').getContext('2d')
    const width=Math.min(c.width,c.height*1.55)
    g.drawImage(c,(c.width-width)/2,0,width,c.height,0,0,180,116)
   }
  }
 }
 requestAnimationFrame(frame)
}
window.addEventListener('resize',()=>paintWave(0))

function tab(mic){
 stop();asr=mic
 $('tts').hidden=$('library').hidden=$('prev').hidden=$('next').hidden=mic
 $('asr').hidden=$('recognizers').hidden=!mic
 document.querySelector('.advanced').href=mic?'compare.html?A=12-kome&B=ralomi-kome#summary':'compare.html'
 $('listenTab').setAttribute('aria-pressed',!mic)
 $('hearTab').setAttribute('aria-pressed',mic)
 choose(current)
 state('idle',idle);drawResults()
}
$('listenTab').onclick=()=>tab(false)
$('hearTab').onclick=()=>tab(true)
$('toAsr').onclick=async()=>{
 if(current.id==='sano'&&!understood){stop();showTerms(()=>$('toAsr').click());return}
 const text=$('line').value.trim()
 if(!text){error('文章を入力してください。');return}
 stop()
 const token=job
 try{
  audio()
  if(!clip||clip.text!==text){
   state('think','声をつくっています')
   const r=await request({id:current.id,text})
   if(token!==job)return
   clip={...r,id:current.id,text}
  }
  const b=context.createBuffer(1,clip.samples.length,clip.rate);b.copyToChannel(clip.samples,0)
  const pcm=await mono(b)
  if(token!==job)return
  tab(true)
  const padded=new Float32Array(pcm.length+7680)
  padded.set(pcm,3840)
  accept(padded,current.name,clip.kana)
 }catch(e){fail(e)}
}
function drawResults(){
 $('delete').hidden=!input
 $('runAsr').disabled=!input||!!recorder
 const quick=$('heardNow')
 quick.hidden=!input
 quick.replaceChildren()
 $('clipLabel').hidden=!!input
 $('clipLabel').textContent='録音は12秒まで。合成した声も「この声を認識」から試せます。'
 for(const id of input?.first||[]){
  const jump=document.createElement('button')
  const tag=document.createElement('b'),transcript=document.createElement('span')
  tag.textContent=ASR[id].name
  transcript.textContent=results[id]?(results[id].heard||'聞き取れませんでした'):runId===id?'認識中…':runId?'待機中':'未認識'
  jump.append(tag,transcript)
  jump.onclick=()=>$('a'+id).scrollIntoView({block:'center'})
  quick.append(jump)
 }
 asrRank.playing(micId||runId,!!runId,!!recorder)
 $('delete').textContent=input?.origin?'音声を外す':'録音を消す'
 for(const id of profiles){
  const item=$('a'+id)
  const x=results[id],line=item.querySelector('.answer')
  const main=item.querySelector('.m')
  main.disabled=!input||!!recorder
  main.title=ASR[id].name+(runId===id?'の認識を停止':'で同じ音声を認識')
  main.setAttribute('aria-label',main.title)
  const status=item.querySelector('.rowStatus')
  status.hidden=micId!==id&&runId!==id
  if(!status.hidden)status.textContent=micId===id?$('state').textContent:'認識中…'
  line.hidden=!x||!status.hidden
  if(line.hidden)continue
  line.replaceChildren(x.heard||'（聞き取れませんでした）')
  const caption=document.createElement('small')
  const raw=$('answer').value.normalize('NFKC').trim(),answer=normalize(raw)
  const errors=edit(answer,normalize(x.heard))
  caption.textContent=unitTime(x.ms)+'　RTF '+x.rtf.toFixed(3)+(raw?(!answer||/[^ぁ-ゖァ-ヶー、。！？!?・\s]/u.test(raw)?'　正解はかなで入力してください。':errors?'　誤り '+errors+' 字　CER '+(100*errors/answer.length).toFixed(1)+'%':'　全文一致'):'')
  line.append(caption)
 }
}
async function recognize(ids){
 if(!input){error('先に音声を録音するか、ファイルを選んでください。');return}
 stop()
 const token=job
 try{
  $('runAsr').textContent='中止'
  for(const id of ids){
   runId=id;state('think',ASR[id].name+'で認識中');drawResults()
   const r=await request({id,pcm:input.samples})
   if(token!==job)return
   results[id]=r
  }
  asrRank.update(results,ids.length===profiles.length)
  stop();drawResults();updateLink()
 }catch(e){if(!isCancel(e)){fail(e);drawResults()}}
}
$('runAsr').onclick=()=>{if(runId){stop();drawResults()}else recognize(asrRank.order.map(v=>v.id))}
$('answer').oninput=drawResults
function accept(samples,name,truth='',selected){
 stop()
 const first=selected?[selected]:['12','ralomi']
 input={samples,rate:16000,name,origin:!!truth,sano:!!truth&&current.id==='sano',first}
 $('answer').value=truth
 results={};asrRank.update(null);state('idle',idle);drawResults()
 recognize(first)
}
$('delete').onclick=()=>{
 stop();input=null;results={};asrRank.update(null);$('answer').value='';state('idle',idle);drawResults()
}
async function mono(buffer){
 if(buffer.duration>12.001||buffer.duration<.15)throw Error('0.15〜12秒の音声を選んでください。')
 const off=new OfflineAudioContext(1,Math.min(192000,Math.ceil(buffer.duration*16000)),16000)
 const n=off.createBufferSource()
 n.buffer=buffer;n.connect(off.destination);n.start()
 return (await off.startRendering()).getChannelData(0).slice()
}
async function decode(file,name,token,selected){
 if(file.size>12*1024*1024)throw Error('12 MiB 以内の音声を選んでください。')
 const samples=await mono(await audio().decodeAudioData(await file.arrayBuffer()))
 if(token===job)accept(samples,name,'',selected)
}
$('fileBtn').onclick=()=>{stop();$('file').click()}
$('file').onchange=async()=>{
 const f=$('file').files[0]
 $('file').value=''
 if(!f)return
 stop()
 try{await decode(f,'音声ファイル',job)}catch(e){fail(e)}
}
function resetMic(){
 recorder=meter=micId=null
 $('autoStop').disabled=false
 $('record').classList.remove('active')
 $('record').innerHTML=icon('mic')+'録音する'
 state('idle',idle)
 drawResults()
}
function endRecord(discard){
 if(!recorder)return
 recorder(discard)
 if(discard)resetMic()
}
$('record').onclick=()=>beginRecord()
function beginRecord(selected){
 if(recorder){endRecord(!meter);return}
 stop()
 const token=job
 try{
  const ctx=audio()
  micId=selected
  const report=text=>{
   $('state').textContent=$('shortState').textContent=text
   if(micId)$('a'+micId).querySelector('.rowStatus').textContent=text
  }
  $('record').innerHTML=icon('stop')+'キャンセル'
  $('autoStop').disabled=true
  state('think','マイクを準備中')
  recorder=record(ctx,{
   automatic:$('autoStop').checked,
   status:report,
   ready:(analyser,automatic)=>{
    meter=analyser
    $('record').classList.add('active')
    $('record').innerHTML=icon('stop')+'停止して認識'
    state('listen',automatic?'声を待っています':'手動停止')
    report($('state').textContent)
    drawResults()
   },
   complete:async({err,pcm,file})=>{
    if(token!==job)return
    resetMic()
    if(err){
     error(err)
     $('shortState').textContent=err
     if(selected)$('error').scrollIntoView({block:'nearest'})
     return
    }
    if(pcm){accept(pcm,'マイク録音','',selected);return}
    try{await decode(file,'マイク録音',token,selected)}
    catch(e){if(token===job)fail(e)}
   }
  })
  drawResults()
 }catch(e){resetMic();fail(e)}
}

let running=false,scores=[],last=''
let scoreMetric='ms',scoreDesc=false
const columns={date:'モデル（公開順）',size:'音響データ',ms:'合成時間',rtf:'RTF',memory:'メモリ増加量'}
const scoreValue=(v,key)=>key==='date'?release(v.id).epoch:key==='size'?v.bytes:key==='memory'?reference?.[v.id]?.memory:v[key]
const sortedScores=()=>ordered(scores,scoreMetric,scoreDesc,scoreValue)
for(const [key,label] of Object.entries(columns)){
 const th=document.createElement('th'),button=document.createElement('button')
 th.dataset.sort=key;button.title=key==='date'?'公開日順':label+'順'
 button.onclick=()=>{scoreDesc=scoreMetric===key?!scoreDesc:key==='date';scoreMetric=key;chart()}
 th.append(button);$('scoreHead').append(th)
}
function chart(){
 for(const th of nodes('th',$('scoreHead'))){
  const key=th.dataset.sort,active=scoreMetric===key
  th.setAttribute('aria-sort',active?(scoreDesc?'descending':'ascending'):'none')
  th.firstChild.textContent=columns[key]+(active?(scoreDesc?' ↓':' ↑'):'')
 }
 $('scores').replaceChildren()
 for(const r of sortedScores()){
  const tr=document.createElement('tr')
  for(const v of [r.name,bytes(r.bytes),r.error?'未計測':unitTime(r.ms),r.error?'—':r.rtf.toFixed(4),reference?mib(reference[r.id].memory):'—']){
   const td=document.createElement('td')
   if(!tr.cells.length){td.append(referenceButton(r.id,r.name));markAdaptation(td,r.id)}
   else td.textContent=v
   tr.append(td)
  }
  $('scores').append(tr)
 }
 $('progress').value=scores.length
 $('csv').disabled=!scores.length||running
}
$('run').onclick=()=>{
 stop()
 const text=$('line').value.trim()
 if(!text){error('文章を入力してください。');return}
 if(text!==last){scores=[];$('msg').textContent=''}
 last=text
 $('benchText').textContent='「'+text+'」'
 chart()
 $('sheet').showModal()
}
$('close').onclick=()=>$('sheet').close()
function finish(){
 running=false;stop()
 $('measure').textContent='計測を始める'
 chart()
}
$('sheet').onclose=()=>{
 finish()
 if(scores.some(v=>!v.error)){
  voiceRank.update(Object.fromEntries(scores.filter(v=>!v.error).map(v=>[v.id,v])),true)
  updateLink()
 }
}
$('measure').onclick=async()=>{
 if(running){finish();$('msg').textContent='中止しました。';return}
 if(!understood){showTerms(()=>measure(voices),true);return}
 measure(voices)
}
async function measure(list){
 $('progress').max=list.length
 stop()
 const token=job
 running=true;scores=[];chart()
 $('measure').textContent='中止'
 try{
  for(const v of list){
   $('msg').textContent=(scores.length+1)+' / '+list.length+'　'+v.name
   try{
    const r=await request({id:v.id,text:last,bench:true})
    if(token!==job)return
    scores.push({...v,...r})
   }catch(e){if(isCancel(e))return;scores.push({...v,error:e.message})}
   chart()
  }
  $('msg').textContent=scores.filter(r=>!r.error).length+' / '+list.length+' モデルを計測しました。'
 }finally{if(token===job)finish()}
}
$('csv').onclick=()=>{
 const rows=[['engine','speaker','acoustic_data_B','synthesis_ms','RTF','rate_Hz','released_JST','reference_worker_B'],...sortedScores().map(v=>[v.name,v.speaker,v.bytes,v.ms?.toFixed(3),v.rtf?.toFixed(5),v.rate,release(v.id).date,reference?.[v.id]?.memory])]
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob(['\ufeff'+rows.map(r=>r.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}))
 a.download='stackchan-voices.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000)
}
function leave(){if($('sanoTerms').open)closeTerms();if(running)finish();else stop();drawResults()}
window.addEventListener('pagehide',leave)
document.addEventListener('visibilitychange',()=>{if(document.hidden)leave()})
tab(micStart);room();loadReference()
