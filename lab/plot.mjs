// SPDX-License-Identifier: Apache-2.0
import {markAdaptation,sourceFor,referenceButton,referenceLink} from './references.mjs?edition=1'
import {valueLabel} from './ranking.mjs?edition=1'
import {icon} from './marks.mjs'

const $=id=>document.getElementById(id)
const short={
 kome:'kome 実機',hybrid:'mame × chibi',chibi:'chibi 蒸留',original:'chibi 原版',mame:'mame',
 min:'kome min',k30:'kome 30k',full:'kome 標準',tsubu:'tsubu',awa:'awa 2 KB',awa754:'awa 754',
 awa500:'awa 500',awa252:'awa 252',sano:'sanoTTS',nano:'Nano',pico:'Pico',zero:'Zero'
}
const axisName={ms:'処理時間',memory:'メモリ増加量',rtf:'RTF'}
const unit={ms:'ms',memory:'MiB',rtf:''}
function scale(max){
 const rough=(max||1)/5,power=10**Math.floor(Math.log10(rough))
 const step=[1,1.5,2,2.5,3,4,5,6,8,10].find(n=>power*n>=rough)*power
 return {step,count:Math.max(1,Math.ceil(max/step))}
}
const svg=(tag,attributes,text)=>{
 const node=document.createElementNS('http://www.w3.org/2000/svg',tag)
 for(const [attr,v] of Object.entries(attributes))node.setAttribute(attr,v)
 if(text)node.textContent=text
 return node
}
function layout(container,items,mic,key,read,focus){
 const w=container.clientWidth,h=container.clientHeight
 const left=key==='rtf'?48:35,right=w-23,bottom=h-52,top=31
 const sx=n=>mic?n/1e7:(Math.log10(n)-2)/5
 const sy=v=>key==='memory'?read(v,key)/1048576:read(v,key)
 const {step,count}=scale(Math.max(...items.map(sy)))
 const graph=svg('svg',{width:w,height:h,'aria-hidden':'true'})
 const line=(x1,y1,x2,y2,c)=>graph.append(svg('line',{x1,x2,y1,y2,class:c}))
 const label=(x,y,t,anchor='middle',c='')=>graph.append(svg('text',{x,y,'text-anchor':anchor,class:c},t))
 const ticks=mic?['0','2','4','6','8','10']:['100 B','1 KB','10 KB','100 KB','1 MB','10 MB']
 for(let j=0;j<ticks.length;j++){
  const x=left+j*(right-left)/5
  line(x,top,x,bottom,'grid')
  label(x,bottom+17,ticks[j])
 }
 for(let j=0;j<=count;j++){
  const y=bottom-j*(bottom-top)/count
  line(left,y,right,y,'grid')
  label(left-7,y+4,String(+(j*step).toFixed(5)),'end')
 }
 label(left,15,axisName[key]+(unit[key]?'（'+unit[key]+'）':''),'start','axisName')
 label((left+right)/2,h-8,mic?'認識モデルのサイズ（MB）':'音響データのサイズ（対数目盛）','middle','axisName')
 const points=items.map(v=>({v,x:left+sx(v.bytes)*(right-left),y:bottom-sy(v)/(step*count)*(bottom-top)}))
 // Keep coordinates exact. Place labels in nearby free space, reserving dots first.
 const occupied=points.map(({x,y})=>[x-9,y-10,x+9,y+10])
 const annotations=[]
 for(const p of [...points].sort((a,b)=>(b.v===focus)-(a.v===focus))){
  const {v,x,y}=p,name=short[v.id]||v.name.replace('chibi-asr ','')
  const width=Array.from(name).reduce((sum,ch)=>sum+(/[^\x00-\xff]/.test(ch)?12:6.8),0)+8
  for(const [dx,dy] of [[0,-18],[0,18],[width/2+8,0],[-width/2-8,0],[0,-34],[0,34],[width/2+5,-22],[-width/2-5,-22],[width/2+5,22],[-width/2-5,22],[0,52],[0,-52]]){
   const tx=Math.min(right-width/2,Math.max(left+width/2,x+dx)),ty=y+dy
   const l=tx-width/2,r=l+width,t=ty-8,b=t+16
   if(t<top-4||b>bottom-1||occupied.some(([a,c,d,e])=>a<r&&d>l&&c<b&&e>t))continue
   occupied.push([l,t,r,b])
   if(Math.hypot(x-tx,y-ty)>23)line(x,y,Math.min(r-6,Math.max(l+6,x)),ty,'lead')
   annotations.push({tx,ty,name,v})
   break
  }
 }
 for(const {tx,ty,name,v} of annotations){
  label(tx,ty+4,name,'middle','dotLabel'+(v===focus?' chosen':''))
  graph.lastChild.dataset.model=v.id
 }
 const dots=points.map(({v,x,y})=>{
  const b=document.createElement('button')
  b.type='button';b.className='dot';b.dataset.model=v.id
  b.title=v.name+' · '+valueLabel('size',v.bytes)+' · '+valueLabel(key,read(v,key))
  b.setAttribute('aria-label',b.title)
  b.setAttribute('aria-pressed',v===focus)
  b.style.left=x+'px';b.style.top=y+'px'
  return b
 })
 container.replaceChildren(graph,...dots)
 return points
}
export function showPlot(rank,mic,hasInput,axis,play){
 const dialog=$('plot'),picker=$('point'),area=$('scatter')
 let key=axis||(rank.metric==='memory'?'memory':'ms')
 let focus=mic?rank.items.find(v=>v.id==='12'):rank.items.find(v=>v.id===new URLSearchParams(location.search).get('voice'))
 let visible,points
 const axes=[...$('axis').querySelectorAll('button')]
 $('plotTitle').textContent=mic?'音声認識を比べる':'声を比べる'
 const show=()=>{
  picker.value=focus.id
  $('plotRef').replaceChildren(referenceLink(sourceFor(focus.id).original),referenceButton(focus.id,'出典の詳細'))
  markAdaptation($('plotRef'),focus.id)
  $('figures').replaceChildren()
  for(const [k,label] of [['size',mic?'認識モデルの容量':'音響データの容量'],['ms','処理時間'],['rtf','RTF'],['memory','メモリ増加量']]){
   const card=document.createElement('div'),title=document.createElement('small'),value=document.createElement('strong')
   title.textContent=label+(rank.device&&k==='memory'?'（参考）':rank.device&&['ms','rtf'].includes(k)?'（端末）':'')
   value.textContent=valueLabel(k,rank.read(focus,k))
   card.append(title,value)
   card.classList.toggle('focus',k===key)
   $('figures').append(card)
  }
  const local=rank.device&&key!=='memory'
  dialog.querySelector('.plotOptions a').href=key==='memory'?'conditions.html#memory':'conditions.html#ranking'
  $('sourceText').textContent=(local?'この端末で計測した '+visible.length+' 種':'Chrome 参考値')+' · '+
   (key==='memory'?'横軸は保存時の容量、縦軸は'+(mic?'認識':'合成')+'後に増えたメモリです。':key==='rtf'?'処理時間 ÷ 音声の長さ。小さいほど高速です。':'左下ほど小さく、短時間で処理できます。')
  points=layout(area,visible,mic,key,rank.read,focus)
 }
 const draw=()=>{
  for(const b of axes)b.setAttribute('aria-pressed',b.dataset.y===key)
  visible=rank.order.filter(v=>Number.isFinite(rank.read(v,key)))
  if(!visible.includes(focus))focus=visible[0]
  picker.replaceChildren(...visible.map(v=>new Option(v.name,v.id)))
  show()
 }
 for(const b of axes)b.onclick=()=>{key=b.dataset.y;draw()}
 $('plotClose').onclick=()=>dialog.close()
 $('tryPoint').innerHTML=icon(mic?(hasInput?'waves':'mic'):'play')+(mic?(hasInput?'認識':'録音する'):'試聴')
 $('tryPoint').onclick=()=>{
  dialog.close()
  play(focus.id)
 }
 function pick(v){
  if(!v)return
  focus=v
  const fromDot=area.contains(document.activeElement)
  show()
  if(fromDot)area.querySelector('.dot[aria-pressed=true]').focus({preventScroll:true})
 }
 picker.onchange=()=>pick(visible.find(v=>v.id===picker.value))
 $('plotPrev').onclick=()=>pick(visible[(visible.indexOf(focus)+visible.length-1)%visible.length])
 $('plotNext').onclick=()=>pick(visible[(visible.indexOf(focus)+1)%visible.length])
 area.onclick=e=>{
  let id=e.target.dataset.model
  if(e.detail&&e.target.classList.contains('dot')){
   const r=area.getBoundingClientRect()
   const near=points.filter(p=>Math.hypot(e.clientX-r.left-p.x,e.clientY-r.top-p.y)<12)
   // Cycle coincident points. The picker also reaches every item by keyboard.
   const at=near.findIndex(p=>p.v===focus)
   if(near.length>1)id=near[(at+1)%near.length].v.id
  }
  if(id)pick(visible.find(v=>v.id===id))
 }
 dialog.showModal()
 draw()
 const resize=new ResizeObserver(()=>{if(dialog.open)show()})
 resize.observe(area)
 dialog.onclose=()=>resize.disconnect()
}
