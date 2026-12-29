// SPDX-License-Identifier: Apache-2.0
import {room} from './room'
import {offline} from './save'
import {japaneseInput} from './japanese-input'
offline()
const $=s=>document.querySelector(s)
const icons={
 repeat:'M3 9h4l5-4v14l-5-4H3zM16 9q3 3 0 6m3-9q6 6 0 12',
 history:'M5 4h13q2 0 2 2v14H6a3 3 0 0 1-3-3V6a2 2 0 0 1 2-2ZM7 4v16m4-11h5m-5 4h3',
 closeLog:'M6 6l12 12M18 6 6 18',
 lights:'M21 14a9 9 0 0 1-11-11 9.4 9.4 0 1 0 11 11Z',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5',
 home:'M3 4v6h6M3.5 10a8.6 8.6 0 1 1 1.7 8',
 prefs:'M4 7h6m4 0h6M4 17h10m4 0h2M14 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0M18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
 type:'M4 5h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2M6 9h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1M6 12h.1m3.9 0h.1m3.9 0h.1m3.9 0h.1M8 15.5h8',
 talk:'M8.5 6a3.5 3.5 0 0 1 7 0v5a3.5 3.5 0 0 1-7 0ZM5 10v1a7 7 0 0 0 14 0v-1M12 18v4M9 22h6',
 hands:'M4 10a8 8 0 1 1 14 5c-2 2-2 7-6 7a4 4 0 0 1-4-4M8 10a4 4 0 1 1 8 0M8 10a3 3 0 0 1 3 3c0 2 2 2 3 1',
 back:'M15 5 8 12l7 7',send:'M12 20V4M5 11l7-7 7 7',stop:'M6 6h12v12H6Z',close:'M6 6l12 12M18 6 6 18'
}
const icon=id=>'<svg aria-hidden="true" viewBox="0 0 24 24" fill="'+(id==='stop'?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round"><path d="'+icons[id]+'"/></svg>'
for(let b of document.querySelectorAll('button[id]'))if(icons[b.id])b.innerHTML=icon(b.id)
let view,night=false,ready=false,session=0,action='idle',hands=false,ac,stream,mic,source,playing,gain,worklet,analyser,clearing,spoken='',last=0
const talk=$('#talk'),hint=$('#hint'),form=$('form'),field=$('#message'),ear=$('#hands')
const keyboard=japaneseInput(form,hint)
let original=''
const worker=new Worker(new URL('./worker.js',import.meta.url),{type:'module'})
const delay=n=>new Promise(ok=>setTimeout(ok,n))
const mono=new Float32Array(512)
let audioDenied=false,level=0,current=null,renderTimer=0
const notebook=$('#notebook')
const exchanges=[]
const examples=['面接が不安','雨が降ってる','猫が好き','何か話して','今日は疲れた']
function suggest(){
 let choices=examples
 const turn=exchanges.at(-1)
 if(turn&&Date.now()-turn.time<59000){
  let quick=['ほかには','どうして','うん','ありがとう']
  if(/めんせつ/.test(turn.a))quick=['うん、お願い','いやだ']
  else if(/ねこ|いぬ/.test(turn.reading))quick=['僕の好きな動物は？','君はどう？']
  else if(/あめ/.test(turn.reading))quick=['おすすめは','ありがとう']
  else if(/まくら/.test(turn.a))quick=['まるかな','ほかには']
  choices=quick.concat(examples)
 }
 $('#choices').replaceChildren(...choices.map(q=>{
  const b=document.createElement('button')
  b.type='button';b.textContent=q
  b.onclick=()=>{field.value=q;form.requestSubmit()}
  return b
 }))
}
function remember(q,a,reading){
 exchanges.push({q,a,reading,time:Date.now()})
 if(exchanges.length>20)exchanges.shift()
}
function logbook(){
 cancel()
 hideTyping()
 const list=$('#transcript')
 list.replaceChildren()
 for(let turn of exchanges){
  for(let [who,msg] of [['あなた',turn.q],['スタックチャン',turn.a]]){
   const entry=document.createElement('div'),tag=document.createElement('small')
   tag.textContent=who
   if(who==='スタックチャン'){
    const repeat=document.createElement('button')
    repeat.className='repeat';repeat.innerHTML=icon('repeat')
    repeat.setAttribute('aria-label','もう一度聞く　'+msg)
    repeat.onclick=()=>{
     notebook.close();cancel()
     try{audio()}catch{audioDenied=true}
     spoken=turn.q;state('think');send('repeat',{q:turn.q,a:turn.a})
    }
    entry.append(repeat)
   }
   entry.append(tag,document.createTextNode(msg));list.append(entry)
  }
 }
 if(!exchanges.length)list.textContent='まだお話ししていません。'
 $('#erase').disabled=!ready
 notebook.showModal()
 list.scrollTop=list.scrollHeight
}
$('#history').onclick=logbook
$('#closeLog').onclick=()=>notebook.close()
$('#erase').onclick=()=>{exchanges.length=0;keyboard.clear();$('#choices').replaceChildren();send('forget');bubble();notebook.close();$('#stats').textContent='履歴と会話の記憶を消しました'}
$('#try').onclick=()=>{notebook.close();typing()}

function draw(now){
 if(view&&document.visibilityState==='visible'&&now-last>=1000/34){
  let rms=0
  if(playing&&analyser){
   analyser.getFloatTimeDomainData(mono)
   for(const v of mono)rms+=v*v
  }
  level*=.89
  view.frame(now/1000,action,Math.min(1,Math.sqrt(rms/512)*10),spoken,level)
  if(action==='listen')talk.style.setProperty('--level',Math.min(1,level).toFixed(2))
  last=now
 }
 requestAnimationFrame(draw)
}
function bubble(q='',a='',partial=false){
 $('#user').classList.toggle('partial',partial)
 for(let [sel,x] of [['#user',q],['#words',a]]){
  const el=$(sel);el.textContent=x;el.hidden=!x
 }
}
function state(next,msg=''){
 action=next
 document.body.dataset.state=next
 const active=['talk','think','listen','request'].includes(action)
 talk.innerHTML=icon(active?'stop':'talk')+(active?(next==='listen'?'聞き取りを中止':'中止する'):'話しかける')
 talk.classList.toggle('active',active)
 ear.setAttribute('aria-pressed',String(hands))
 hint.textContent=msg
}
function send(cmd,q){worker.postMessage({cmd,id:session,q,mode:$('#speed').value})}
function audio(){
 if(!ac||ac.state==='closed'){
  ac=new AudioContext()
  gain=ac.createGain();gain.gain.value=Number($('#volume').value)/100;gain.connect(ac.destination)
  analyser=ac.createAnalyser();analyser.fftSize=512;analyser.connect(gain)
 }
 audioDenied=false; if(ac.state!=='running')ac.resume().catch(()=>{audioDenied=true})
}
function release(){
 mic?.disconnect();if(mic)mic.port.onmessage=null
 source?.disconnect();mic=source=null
 stream?.getTracks().forEach(t=>t.stop());stream=null
}
function cancel(){
 session++;clearTimeout(clearing);hands=false;release()
 hush()
 send('stop');spoken=original='';bubble();state('idle')
}
function settle(msg=''){
 clearTimeout(clearing)
 if(hands&&mic){state('wake',msg||'「スタックちゃん」と呼んでみて');send('wake')}
 else{release();state('idle',msg)}
 clearing=setTimeout(()=>{bubble();hint.textContent=hands?'「スタックちゃん」と呼んでみて':''},5400)
}
function typing(msg){
 cancel();suggest();keyboard.refresh();form.hidden=false;$('.actions').hidden=true
 hint.textContent=msg||''
 field.focus({preventScroll:true});$('#choices').scrollLeft=0;keepAboveKeyboard()
}
function keepAboveKeyboard(){
 const visible=window.visualViewport
 const gap=visible&&!form.hidden?Math.max(0,innerHeight-visible.height-visible.offsetTop):0
 $('main').style.setProperty('--keyboard',gap+'px')
}
window.visualViewport?.addEventListener('resize',keepAboveKeyboard)
window.visualViewport?.addEventListener('scroll',keepAboveKeyboard)
function hideTyping(){form.hidden=true;keepAboveKeyboard();$('.actions').hidden=false;field.blur();hint.textContent=''}
async function listen(wake=false){
 if(!ready||$('dialog[open]'))return
 hideTyping();cancel()
 const run=session
 state('request','マイクを準備しています')
 try{
  audio()
  if(!navigator.mediaDevices?.getUserMedia||!ac.audioWorklet)throw Error('mic')
  const capture=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true,channelCount:1}})
  if(run!==session){capture.getTracks().forEach(t=>t.stop());return}
  stream=capture
  if(!worklet)worklet=ac.audioWorklet.addModule(new URL('./mic.js',import.meta.url))
  await worklet
  if(run!==session)return
  await ac.resume()
  if(run!==session)return
  mic=new AudioWorkletNode(ac,'stack-mic',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]})
  mic.port.onmessage=({data})=>{
    if(action==='listen'){let sum=0;for(let x of data)sum+=x*x;level=Math.max(level*.76,Math.min(1,Math.sqrt(sum/data.length)*10))}
    if(run===session&&(action==='listen'||action==='wake'))worker.postMessage({cmd:'frame',id:session,pcm:data},[data.buffer])
  }
  source=ac.createMediaStreamSource(stream)
  source.connect(mic);mic.connect(ac.destination)
  stream.getAudioTracks()[0].onended=()=>{if(run===session){cancel();hint.textContent='マイクの接続が切れました'}}
  hands=wake;state(wake?'wake':'listen',wake?'「スタックちゃん」と呼んでみて':'どうぞ、話してね')
  send(wake?'wake':'listen')
 }catch(e){
  if(run!==session)return
  worklet=null;typing(e.name==='NotAllowedError'?'マイクの許可が必要です。文字でも話せます':'マイクが使えないので、文字で話しかけてね')
 }
}
function tap(){
 if(!ready||$('dialog[open]'))return
 if(!form.hidden){hideTyping();return}
 if(action==='wake'){clearTimeout(clearing);bubble();state('listen','どうぞ、話してね');send('listen');return}
 if(action==='idle')listen()
 else cancel()
}
talk.onclick=tap
ear.onclick=()=>hands?cancel():listen(true)
$('#type').onclick=()=>typing()
$('#back').onclick=()=>{hideTyping();cancel()}
form.onsubmit=e=>{
 e.preventDefault()
 if(!ready||form.hidden)return
 const message=keyboard.submission()
 if(!message)return
 try{audio()}catch{audioDenied=true}
 keyboard.clear();hideTyping();cancel()
 original=message.original
 state('think');send('text',message.q)
}
function failed(){
 cancel();ready=false
 for(const e of [talk,ear,$('#send')])e.disabled=true
 hint.textContent='読み込みに失敗しました。ページを再読み込みしてください'
}
worker.onerror=failed
worker.onmessage=async({data:d})=>{
 if(d.type==='progress'){hint.textContent='声の準備中　'+(d.n/1000000).toFixed(1)+' / 14.8 MB';return}
 if(d.type==='fatal'){console.warn(d.message);failed();return}
 if(d.type==='ready'){
  ready=true;state('idle',view?'頭をタップで会話　耳のボタンで呼びかけ待ち':'文字か声で話しかけてね')
  for(const e of [talk,ear,$('#send')])e.disabled=false
  clearing=setTimeout(()=>{if(action==='idle'&&form.hidden)hint.textContent=''},5000)
  return
 }
 if(d.id!==session)return
 switch(d.type){
 case 'speech':clearTimeout(clearing);bubble();hint.textContent='';break
 case 'wake':clearTimeout(clearing);bubble();state('listen','どうぞ、話してね');break
 case 'partial':if(action==='listen')bubble(d.q,'',!!d.q);break
 case 'timeout':bubble();settle('もう一度、話しかけてね');break
 case 'invalid':case 'error':
  hush();if(d.answer)bubble(spoken,d.answer)
  settle(d.answer?'声を出せませんでした':'もう少し短く話してみてね');break
 case 'heard':
  clearTimeout(clearing)
  if(!hands)release()
  spoken=original||d.q;bubble(spoken);state('think');break
 case 'stats':{
  const desc=d.asr===null?'文字入力':'認識 '+d.asr+' ms'
  $('#stats').textContent=(d.route?d.route+'　':'')+desc+'　対話 '+d.lm+' ms　合成 '+d.tts+' ms　最初の音声 '+d.first+' ms　RTF '+(d.tts/d.ms).toFixed(3)
  break
 }
 case 'pcm':queue(d);break
 }
}
function hush(){
 clearTimeout(renderTimer);level=0
 if(current)for(const node of current.nodes){node.onended=null;node.stop();node.disconnect()}
 playing=current=null
}
function queue(d){
 if(d.at===0){
  const pause=!d.replay&&d.mode==='device'?Math.max(0,(d.asr===null?0:Math.min(3700,260+155*d.q.length))+420-d.first-d.lm-(d.asr||0)):0
  current={id:d.id,nodes:new Set(),begun:false,segments:[],cursor:0,q:original||d.q,reading:d.q,a:d.answer,replay:d.replay}
  if(pause>0)renderTimer=setTimeout(()=>startVoice(d.id),pause)
  else current.begun=true
 }
 if(!current||current.id!==d.id)return
 current.segments.push(d)
 if(current.begun)startVoice(d.id)
}
function startVoice(id){
 const c=current
 if(!c||id!==session||document.hidden)return
 if(!c.cursor){
  bubble(c.q,c.a);if(!c.replay)remember(c.q,c.a,c.reading)
  if(audioDenied||!ac||ac.state!=='running'){hush();settle('音声を再生できませんでした');return}
  state('talk');view?.express?.(c.a)
  c.cursor=ac.currentTime+.052
 }
 c.begun=true
 for(const part of c.segments){
  const data=new Int16Array(part.buffer),buf=ac.createBuffer(1,data.length,24000)
  const f=buf.getChannelData(0);for(let i=0;i<data.length;i++)f[i]=data[i]/32768
  const s=ac.createBufferSource();s.buffer=buf;s.connect(analyser);playing=s;c.nodes.add(s)
  s.onended=async()=>{
   s.disconnect();c.nodes.delete(s)
   if(id!==session||part.at+data.length<part.total)return
   playing=null
   await delay(280)
   if(id===session&&c===current){current=null;settle()}
  }
  c.cursor=Math.max(c.cursor,ac.currentTime)
  s.start(c.cursor);c.cursor+=data.length/24000
 }
 c.segments.length=0
}
$('#lights').onclick=()=>{
 night=!night;view?.lighting(night)
 document.body.classList.toggle('dark',night)
 $('#lights').innerHTML=icon(night?'sun':'lights')
 $('#lights').setAttribute('aria-label',night?'昼にする':'夜にする')
}
$('#home').onclick=()=>view?.reset()
$('#prefs').onclick=()=>{if(hands||stream||action==='request')cancel();$('dialog').showModal()}
$('#close').onclick=()=>$('dialog').close()
$('#volume').oninput=e=>{if(gain)gain.gain.value=e.target.value/100;$('output').value=e.target.value+'%'}
document.onkeydown=e=>{if(e.key==='Escape'&&!$('dialog[open]')){hideTyping();cancel()}}
document.addEventListener('visibilitychange',()=>{if(document.hidden&&(stream||action==='request'||playing||action==='think'))cancel()})
window.addEventListener('pagehide',cancel)
for(let el of document.querySelectorAll('dialog'))el.addEventListener('click',e=>{
 const b=el.getBoundingClientRect()
 if(e.target===el&&(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom))el.close()
})
try{view=room($('#space'),tap,()=>$('#lights').click(),logbook);requestAnimationFrame(draw)}
catch(e){console.error(e);$('#home').hidden=$('#lights').hidden=true;$('#space').hidden=true;$('.logo h1').textContent+=' · 音声のみ'}
