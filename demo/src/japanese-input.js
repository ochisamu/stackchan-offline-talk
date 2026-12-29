// SPDX-License-Identifier: Apache-2.0
import Yomi from './vendor/mame-yomi/mame-yomi.js'
import weights from './vendor/mame-yomi/mame-yomi.bin'

let model
const hira=s=>s.normalize('NFKC').replace(/[ァ-ヶ]/g,c=>String.fromCharCode(c.charCodeAt(0)-96))
const letters=/[\p{L}\p{N}ー]/u
const needsReading=/[\p{Script=Han}\p{N}a-zA-Z]/u
const kana=/^[ぁ-ゖー]+$/u

// Keep punctuation in the model input for context. Only discard it after
// prediction. A missing character stays visible for manual correction.
export function analyze(text){
 const raw=text.trim().normalize('NFKC')
 if(!needsReading.test(raw))return {mixed:false,reading:clean(raw)}
 model??=Yomi.load(weights)
 // Resolve ambiguous word readings before prediction. Leave 空 in
 // 席が空いた and 空を見る to their own context.
 const phrase=raw.replace(/((?:おなか|お腹|腹|はら)(?:が|の|は|も)?)空(?=[いくきかけこ])/gu,'$1す')
                 .replace(/何曜日/gu,'なんようび')
 const parts=model.read(phrase)
 let reading=''
 for(const {c,r,from} of parts){
  // This field is a written reading, so retain particles as typed.
  if(c==='は'||c==='へ')reading+=c
  else if(r)reading+=r
  else if(from==='kana'&&letters.test(c))reading+=c
 }
 return {mixed:true,reading:hira(reading)}
}
function clean(text){
 return hira(text).replace(/[\p{P}\p{Z}\p{S}\p{M}\s\u200d]/gu,'')
}
export function validateReading(text){
 const q=clean(text)
 if(!q)return {error:'日本語でひとこと入力してね'}
 if(!kana.test(q))return {error:'読みをひらがなかカタカナで教えてね'}
 if(q.length>80)return {error:'読みが80文字に収まるように短くしてね'}
 return {q}
}

// The original field owns the message. Editing the small reading field
// never rewrites the displayed message or triggers another conversion.
export function japaneseInput(form,hint){
 const input=form.querySelector('#message'),line=form.querySelector('#reading')
 const kanaInput=form.querySelector('#readingKana'),choices=form.querySelector('#choices')
 let source=null,composing=false,timer,imeEnter=false
 function refresh(){
  clearTimeout(timer)
  if(source===input.value)return
  source=input.value
  let result
  try{result=analyze(source)}
  catch{result={mixed:true,reading:''}}
  kanaInput.value=result.reading
  line.hidden=!result.mixed
  choices.hidden=!!source.trim()
  kanaInput.disabled=line.hidden
  kanaInput.scrollLeft=0
 }
 function edit(e){
  hint.textContent=''
  if(e.target!==input)return
  clearTimeout(timer)
  choices.hidden=!!input.value.trim()
  // An unfinished IME conversion is not a sentence.
  if(composing||e.isComposing){line.hidden=true;source=null;return}
  if(!input.value)return refresh()
  timer=setTimeout(refresh,65)
 }
 form.addEventListener('keydown',e=>{
  // Let the IME handle Enter, even if compositionend precedes the submit.
  if(e.key==='Enter'&&(composing||e.isComposing||e.keyCode===229)){
   imeEnter=true
   setTimeout(()=>{imeEnter=false},0)
  }
 })
 form.addEventListener('compositionstart',()=>{composing=true;clearTimeout(timer)})
 form.addEventListener('compositionend',e=>{composing=false;edit(e)})
 form.addEventListener('input',edit)
 function submission(){
  if(composing||imeEnter)return null
  refresh()
  const {q,error}=validateReading(kanaInput.value)
  if(error){
   hint.textContent=error
   const target=line.hidden?input:kanaInput
   target.focus({preventScroll:true})
   return null
  }
  return {original:source.trim(),q}
 }
 function clear(){
  composing=false;source=null;input.value='';refresh()
 }
 return {refresh,submission,clear}
}
