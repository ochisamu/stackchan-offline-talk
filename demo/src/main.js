// SPDX-License-Identifier: Apache-2.0
import {room} from './room'
const $=s=>document.querySelector(s)
const icons={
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
for(let b of document.querySelectorAll('button[id]'))b.innerHTML=icon(b.id)
let view,night=false,ready=false,session=0,action='idle',hands=false,ac,stream,mic,source,playing,gain,worklet,analyser,clearing,spoken='',last=0
const talk=$('#talk'),hint=$('#hint'),form=$('form'),field=$('form input'),ear=$('#hands')
const worker=new Worker(new URL('./worker.js',import.meta.url),{type:'module'})
const delay=n=>new Promise(ok=>setTimeout(ok,n))
const mono=new Float32Array(512)
let audioDenied=false
function draw(now){
 if(view&&document.visibilityState==='visible'&&now-last>=1000/34){
  let rms=0
  if(playing&&analyser){
   analyser.getFloatTimeDomainData(mono)
   for(const v of mono)rms+=v*v
  }
  view.frame(now/1000,action,Math.min(1,Math.sqrt(rms/512)*10),spoken)
  last=now
 }
 requestAnimationFrame(draw)
}
function bubble(q='',a=''){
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
 if(playing){playing.onended=null;playing.stop();playing=null}
 send('stop');spoken='';bubble();state('idle')
}
function settle(msg=''){
 clearTimeout(clearing)
 if(hands&&mic){state('wake',msg||'「スタックちゃん」と呼んでみて');send('wake')}
 else{release();state('idle',msg)}
 clearing=setTimeout(()=>{bubble();hint.textContent=hands?'「スタックちゃん」と呼んでみて':''},5400)
}
function typing(msg){
 cancel();form.hidden=false;$('.actions').hidden=true
 hint.textContent=msg||'例　おはよう　／　きょうはつかれた'
 field.focus()
}
function hideTyping(){form.hidden=true;$('.actions').hidden=false;field.blur();hint.textContent=''}
async function listen(wake=false){
 if(!ready||$('dialog').open)return
 hideTyping();cancel()
 const run=session
 state('request','マイクを準備しています')
 try{
  audio()
  if(!navigator.mediaDevices?.getUserMedia||!ac.audioWorklet)throw Error('mic')
  const capture=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true,channelCount:1}})
  if(run!==session){capture.getTracks().forEach(t=>t.stop());return}
  stream=capture
  if(!worklet)worklet=ac.audioWorklet.addModule('./mic.js')
  await worklet
  if(run!==session)return
  await ac.resume()
  if(run!==session)return
  mic=new AudioWorkletNode(ac,'stack-mic',{numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]})
  mic.port.onmessage=({data})=>{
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
 if(!ready)return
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
 if(!ready)return
 const q=field.value.normalize('NFKC').replace(/[、。！!？?….,\s]+/gu,'')
 if(!/^[ぁ-ゖァ-ヶー]{1,80}$/u.test(q)){hint.textContent='ひらがな・カタカナで入力してね';return}
 try{audio()}catch{audioDenied=true}
 field.value='';hideTyping();cancel();state('think');send('text',q)
}
function failed(){
 cancel();ready=false
 for(const e of [talk,ear,$('#send')])e.disabled=true
 hint.textContent='読み込みに失敗しました。ページを再読み込みしてください'
}
worker.onerror=failed
worker.onmessage=async({data:d})=>{
 if(d.type==='progress'){hint.textContent='声の準備中　'+(d.n/1000000).toFixed(1)+' / 12.9 MB';return}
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
 case 'timeout':settle('もう一度、話しかけてね');break
 case 'invalid':case 'error':
  if(d.answer)bubble(spoken,d.answer)
  settle(d.answer?'声を出せませんでした':'もう少し短く話してみてね');break
 case 'heard':
  clearTimeout(clearing)
  if(!hands)release()
  spoken=d.q;bubble(d.q);state('think');break
 case 'voice':{
  $('#stats').textContent=(d.asr===null?'文字入力':'認識 '+d.asr+' ms')+'　対話 '+d.lm+' ms　合成 '+d.tts+' ms　RTF '+(d.tts/d.ms).toFixed(3)
  // Simulated device pacing, anchored to the end of VAD, not raw microphone time.
  if(d.mode==='device')await delay(Math.max(0,(d.asr===null?0:Math.min(4100,370+180*d.q.length))+430-d.tts-d.lm))
  if(d.id!==session||document.hidden)return
  bubble(d.q,d.answer)
  if(audioDenied||!ac||ac.state!=='running'){settle('音声を再生できませんでした');return}
  const data=new Int16Array(d.buffer),buffer=ac.createBuffer(1,data.length,24000)
  const f=buffer.getChannelData(0);for(let i=0;i<data.length;i++)f[i]=data[i]/32768
  const s=ac.createBufferSource();s.buffer=buffer;s.connect(analyser);playing=s
  state('talk')
  s.onended=async()=>{
    if(d.id!==session)return
    playing=null;s.disconnect()
    await delay(280)
    if(d.id===session)settle()
  }
  s.start();break
 }
 }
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
document.onkeydown=e=>{if(e.key==='Escape'&&!$('dialog').open){hideTyping();cancel()}}
document.addEventListener('visibilitychange',()=>{if(document.hidden&&(stream||action==='request'||playing||action==='think'))cancel()})
window.addEventListener('pagehide',cancel)
try{view=room($('#space'),tap);requestAnimationFrame(draw)}
catch(e){console.error(e);$('#home').hidden=$('#lights').hidden=true;$('#space').hidden=true;$('.logo h1').textContent+=' · 音声のみ'}
