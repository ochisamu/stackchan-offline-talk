// SPDX-License-Identifier: Apache-2.0
import {bytes,voices} from './catalog.mjs'
import {ASR} from './core.mjs'
import {referenceButton,markAdaptation} from './references.mjs?edition=1'
import {release} from './releases.mjs'
import {glyph,icon} from './marks.mjs'

// ASR rows share the icon of their model family. Depth and precision are labels.
export const recognizers=Object.entries(ASR).map(([id,v])=>{
 const ralomi=id==='ralomi'
 return {...v,id,name:ralomi?v.name:'chibi-asr '+v.name,speaker:v.note,icon:ralomi?'ralomi':'chibi'}
})
export const metrics={date:'公開日',size:'サイズ',ms:'速度',memory:'メモリ'}
export const unitTime=n=>(n<10?n.toFixed(2):n.toFixed(1))+' ms'
export const mib=n=>(n/1048576).toFixed(2)+' MiB'
export const valueLabel=(key,n)=>{
 if(!Number.isFinite(n))return '未計測'
 return key==='size'?bytes(n):key==='ms'?unitTime(n):key==='memory'?mib(n):n.toFixed(5)
}
export function ordered(items,metric,desc,read){
 return [...items].sort((a,b)=>{
  const x=read(a,metric),y=read(b,metric)
  if(!Number.isFinite(x)||!Number.isFinite(y))return Number.isFinite(y)-Number.isFinite(x)
  return (desc?y-x:x-y)||release(b.id).epoch-release(a.id).epoch
 })
}
const $=id=>document.getElementById(id)
export function ranking({mic=false,recordWith,activate,reorder,initial,reverse}){
 const items=mic?recognizers:voices
 const box=$(mic?'asrRows':'voices')
 const panel=$(mic?'recognizers':'library')
 const controls=panel.querySelector('.sorting'),guide=panel.querySelector('.guide')
 const rows=new Map()
 let metric=Object.hasOwn(metrics,initial)?initial:'date',desc=(metric==='date')!==!!reverse
 let reference,local=null,order=[],device=false
 const buttons=Object.keys(metrics).map(key=>{
  const b=document.createElement('button')
  b.dataset.sort=key
  b.textContent=metrics[key]
  b.onclick=()=>{
   desc=key===metric?!desc:key==='date'
   metric=key;if(key==='ms'&&!reference)device=true
   draw();reorder()
  }
  controls.append(b)
  return b
 })
 const info=document.createElement('span'),basis=document.createElement('button')
 const methods=document.createElement('a')
 methods.textContent='見方'
 methods.setAttribute('aria-label','公開日と計測方法を確認')
 basis.onclick=()=>{device=!device;draw();reorder()}
 guide.replaceChildren(info,basis,methods)
 for(const item of items){
  const row=document.createElement('div')
  row.className='v modelRow'+(mic?' listenRow':'')
  row.dataset.key=item.icon
  row.dataset.id=item.id
  if(mic)row.id='a'+item.id
  const main=document.createElement('button')
  main.className='m'
  main.dataset.pick=item.id
  main.innerHTML=glyph(item.icon)+'<span class="modelText"><span class="editionTitle"><strong></strong></span><span class="meta"></span></span><span class="rankValue"></span><span class="playRow"></span><span class="meter" aria-hidden="true"><i></i></span>'
  main.querySelector('strong').textContent=item.name
  markAdaptation(main.querySelector('.editionTitle'),item.id)
  main.onclick=()=>activate(item.id)
  row.append(main,referenceButton(item.id))
  if(mic){
   const answer=document.createElement('div')
   answer.hidden=true;answer.className='answer';row.append(answer)
   // A fresh capture and a replay of the previous PCM are separate actions.
   main.querySelector('.playRow').remove()
   const button=document.createElement('button')
   button.className='playRow rowMic'
   button.type='button'
   button.dataset.record=item.id
   button.onclick=()=>recordWith(item.id)
   main.after(button)
   const status=document.createElement('div')
   status.className='rowStatus'
   status.hidden=true
   row.append(status)
  }
  rows.set(item.id,row)
 }
 function read(item,key){
  if(key==='date')return release(item.id).epoch
  if(key==='size')return item.bytes
  return (device&&key!=='memory'?local:reference)?.[item.id]?.[key]
 }
 function draw(){
  const dated=metric==='date',log=metric==='size'&&!mic
  order=ordered(items,metric,desc,read)
  box.dataset.metric=metric
  const max=Math.max(0,...items.map(v=>read(v,metric)||0))
  for(const b of buttons){
   const key=b.dataset.sort,chosen=metric===key
   b.setAttribute('aria-pressed',chosen)
   b.textContent=metrics[key]+(chosen?(desc?' ↓':' ↑'):'')
   b.title=chosen?'並びを反転':metrics[key]+'順'
   b.setAttribute('aria-label',metrics[key]+(chosen?(desc?' 降順、押して反転':' 昇順、押して反転'):'で並べる'))
   b.disabled=!reference&&(key==='memory'||(key==='ms'&&!local))
  }
  basis.hidden=metric!=='ms'||!local||!reference
  basis.textContent=device?'参考値に戻す':'端末の結果を使う'
  const memory=metric==='memory',size=metric==='size'
  const storage=mic?'認識モデル':'音響データ'
  const usage='Chromeで'+(mic?'認識':'合成')+'後に増えたメモリ'
  methods.href=memory?'conditions.html#memory':'conditions.html#ranking'
  info.textContent=dated?(desc?'新しい順':'古い順')+' · 日本時間':
   size?storage+'の容量 · '+(desc?'大きい順':'小さい順')+(log?'（対数）':''):
   memory?usage+'（参考値）':
   (device?'この端末':'Chrome 参考値')+' · '+(desc?'遅い順':'速い順')
  for(const [i,v] of order.entries()){
   const r=rows.get(v.id),key=read(v,metric)
   const date=release(v.id)
   r.querySelector('.meta').textContent=v.speaker+(size||memory?'':' · '+bytes(v.bytes).replace(' ','\u00a0'))
   const value=r.querySelector('.rankValue')
   value.textContent=dated?date.date.replaceAll('-','.'):valueLabel(metric,key)
   value.title=dated?date.label:size?storage+' '+v.bytes.toLocaleString('ja-JP')+' B':memory?usage+' '+value.textContent:value.textContent
   const bar=r.querySelector('.meter')
   bar.hidden=dated||!Number.isFinite(key)||!max
   if(!bar.hidden){
    const ratio=log?Math.log(key/100)/Math.log(max/100):key/max
    bar.firstChild.style.width=100*ratio+'%'
   }
   if(box.children[i]!==r)box.insertBefore(r,box.children[i]||null)
  }
 }
 draw()
 return {
  get order(){return order},get metric(){return metric},get desc(){return desc},
  get device(){return device},get items(){return items},read,
  unavailable(){
   if(!reference&&['ms','memory'].includes(metric)){metric='date';desc=true;draw()}
  },
  receive(data){reference=data;draw()},
  update(data,automatic=false){
   local=data
   device=!!data&&(automatic||device)
   if(automatic){metric='ms';desc=false}
   if(!reference&&!local&&metric==='ms'){metric='date';desc=true}
   draw()
  },
  playing(id,busy,capturing=false){
   for(const [key,r] of rows){
    const active=key===id
    r.classList.toggle('active',active)
    r.querySelector('.m').setAttribute('aria-pressed',active)
    if(mic){
     const button=r.querySelector('.rowMic')
     const live=capturing&&active
     const name=r.querySelector('strong').textContent
     const label=live?'録音を停止':name+'で新しく録音'
     button.disabled=capturing&&!active
     button.setAttribute('aria-label',label)
     button.setAttribute('aria-pressed',String(live))
     button.title=label
     r.classList.toggle('recording',live)
    }
    const symbol=active&&(mic?capturing:busy)?'stop':mic?'mic':'play'
    const el=r.querySelector('.playRow')
    if(el.dataset.symbol!==symbol){el.innerHTML=icon(symbol);el.dataset.symbol=symbol}
   }
  }
 }
}
