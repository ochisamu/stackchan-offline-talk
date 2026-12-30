// SPDX-License-Identifier: Apache-2.0
import {ASR,TTS,cases} from './core.mjs'
import {referenceButton,isAdaptation} from './references.mjs?edition=1'
import {release} from './releases.mjs'
import {initAudio} from './audio.mjs?vad=1'
const $=id=>document.getElementById(id)
const all=q=>[...document.querySelectorAll(q)]
const recent=(a,b)=>release(b).epoch-release(a).epoch
const keys=Object.keys(ASR).sort(recent), voices=Object.keys(TTS).sort(recent)
const format=(n,d=2)=>n.toFixed(d)
const unit=1048576,limit=16*unit,mib=x=>format(x/unit)
const delta=(n,d=2)=>Math.abs(n)<.5*10**-d?'±0':(n<0?'−':'+')+format(Math.abs(n),d)
const stat=x=>x.errors/x.chars*100
const labels=['A','B']
const tag=i=>'<span class="badge '+(i?'b':'a')+'">'+labels[i]+'</span>'
const robot=i=>'<svg class="robot" viewBox="0 0 150 130" aria-hidden="true">'+
 '<ellipse cx="76" cy="116" rx="53" ry="9" fill="currentColor" opacity=".14"/>'+
 '<g stroke="currentColor" stroke-width="2" stroke-linejoin="round">'+
 '<rect x="39" y="78" width="77" height="36" rx="12" fill="var(--tint)"/>'+
 '<path d="M45 85h60v17q0 8-8 8H53q-8 0-8-8Z" fill="#fffdf5"/>'+
 '<path d="M68 103h14" stroke-linecap="round" stroke-width="4"/>'+
 '<g transform="rotate('+(i?6:-6)+' 75 58)"><rect x="16" y="15" width="117" height="80" rx="20" fill="var(--tint)"/>'+
 '<rect x="20" y="12" width="109" height="79" rx="18" fill="#fffef7"/>'+
 '<rect x="28" y="20" width="93" height="62" rx="12" fill="#193838" stroke="#132c2c"/>'+
 '<path d="M36 29q0-3 5-3h42" opacity=".18" stroke="white" fill="none" stroke-linecap="round"/>'+
 '<g stroke="#faffea" fill="none" stroke-width="4.5" stroke-linecap="round">'+
 (i?'<path d="M47 51q5-9 10 0m35 0q5-9 10 0M70 57q5 7 10 0"/>':'<path d="M52 48v4m45-4v4M70 57q5 7 10 0"/>')+
 '</g><path d="M43 60h8m47 0h8" stroke="var(--tint)" stroke-width="4" stroke-linecap="round"/>'+
 '<circle cx="75" cy="86" r="1.5" stroke="none" fill="currentColor"/></g>'+
 '<path d="'+(i?'M11 35l-7-3m9-5-3-6M137 41l6-4m-5 14h8':'M130 14l4-7m3 13 8-3M12 54l-8-2m8 12-7 3')+'" stroke-linecap="round" stroke-width="3"/></g></svg>'
const opts=(models,ids,compact)=>ids.map(k=>'<option value="'+k+'">'+models[k].name+(isAdaptation(k)?'（非公式）':'')+(compact?(models===ASR?' '+models[k].note.split(' ')[0]:''):'　'+models[k].note)+'</option>').join('')
let pair=[['12','kome'],['46','chibi']],stats,reference,local=false
let page='summary',busy=false,abort
const params=new URLSearchParams(location.search)
for(const i of [0,1]){
 const [a,t]=(params.get(labels[i])||'').split('-')
 if(keys.includes(a)&&voices.includes(t))pair[i]=[a,t]
}
for(const id of ['extra','wake'])$(id).checked=params.get(id)!=='0'
$('configs').innerHTML=pair.map((_,i)=>'<div class="config '+(i?'b':'a')+'">'+tag(i)+robot(i)+'<section>'+
 '<label>音声認識 · ASR<small class="weight"></small><select id="asr'+i+'" aria-label="'+labels[i]+' 音声認識"></select></label>'+
 '<label>音声合成 · TTS<small class="weight"></small><select id="tts'+i+'" aria-label="'+labels[i]+' 音声合成"></select></label><div class="configRefs"></div></section></div>').join('')
const compact=matchMedia('(max-width:760px)')
function selectors(){
 for(const [i,[a,t]] of pair.entries()){
  $('asr'+i).innerHTML=opts(ASR,keys,compact.matches)
  $('tts'+i).innerHTML=opts(TTS,voices,compact.matches)
  $('asr'+i).value=a
  $('tts'+i).value=t
  $('tts'+i).closest('section').querySelector('.configRefs').replaceChildren(
   referenceButton(a,'ASR 出典'),referenceButton(t,'TTS 出典'))
  for(const [key,n] of [['asr',ASR[a].bytes],['tts',TTS[t].bytes]]){
   const info=$(key+i).previousElementSibling
   info.textContent=n<unit?format(n/1024,1)+' KiB':mib(n)+' MiB'
   info.title='重み '+n.toLocaleString('ja')+' バイト'
  }
 }
}
compact.onchange=selectors
selectors()
$('filter').innerHTML+=opts(TTS,voices,true)
const table=(head,rows)=>'<table><thead><tr>'+head.map(s=>'<th scope="col">'+s+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
const palette=['#396f74','#e0a157','#839cbe','#b4c5c1','#d9b6a0','#849086','#ac99bb']
const categories=['ASR','TTS','対話モデル','アプリ等','読み・補助表','対話拡張','呼びかけ']
const parts=([a,t])=>[ASR[a].bytes,TTS[t].bytes,3145648,65536+2096144,t==='kome'?174976:568192,$('extra').checked?2520896:0,$('wake').checked?136400:0]
const sum=xs=>xs.reduce((s,n)=>s+n,0)
const total=c=>sum(parts(c))
function flash(){
 const sizes=pair.map(parts),totals=sizes.map(sum)
 const max=Math.max(...totals,limit)
 $('bars').innerHTML=sizes.map((xs,i)=>{
  const free=limit-totals[i]
  return '<div class="bar">'+tag(i)+'<div class="rail" style="--tick:'+100*unit/max+'%">'+xs.map((x,j)=>'<span style="width:'+100*x/max+'%;background:'+palette[j]+'" title="'+categories[j]+' '+x.toLocaleString('ja')+' B"></span>').join('')+
  (max>limit?'<span class="boundary'+(free<0?' cut':'')+'" style="left:'+100*limit/max+'%;width:'+100*Math.max(0,-free)/max+'%"></span>':'')+'</div><b>'+mib(totals[i])+' MiB</b><strong class="'+(free<0?'over':'')+'">'+(free<0?'超過 ':'空き ')+mib(Math.abs(free))+' MiB</strong></div>'
 }).join('')
 $('legend').innerHTML=categories.map((k,j)=>sizes[0][j]?'<span><i style="background:'+palette[j]+'"></i>'+k+'</span>':'').join('')+'<b>B − A　'+delta((totals[1]-totals[0])/unit)+' MiB</b>'
 $('sizes').innerHTML=table(['容量（バイト）','A','B','差分 B − A'],categories.map((k,j)=>[k,...sizes.map(x=>x[j].toLocaleString('ja')),delta(sizes[1][j]-sizes[0][j],0)]))
}
const metric=(name,values,u,d,scale=0,diff=u)=>{
 const max=Math.max(...values,scale)||1
 return '<div class="metric"><h3>'+name+'<span>B − A　'+delta(values[1]-values[0],d)+diff+'</span></h3>'+values.map((v,i)=>'<div class="track '+(i?'b':'a')+'">'+tag(i)+'<i><span style="width:'+100*v/max+'%"></span></i><strong>'+format(v,d)+u+'</strong></div>').join('')+'</div>'
}
const block=(title,caption,content,note)=>'<section class="panel"><div class="title"><h2>'+title+'</h2><span class="pill">'+caption+'</span></div>'+content+'<p class="note">'+note+'</p></section>'
function metrics(){
 const asr=pair.map(([k])=>stats[k]),tts=pair.map(([,k])=>stats[k])
 const group=(xs,prop)=>xs.map(v=>v[prop])
 $('metrics').innerHTML=block('認識の速さ','ASR · 18本',metric('平均処理時間',group(asr,'ms'),' ms',2)+metric('RTF',group(asr,'rtf'),'',4),'同じ合成音声を認識。RTF は音声の長さに対する処理時間の比です。')+
 block('合成の速さ','TTS · 6文',metric('平均処理時間',group(tts,'ms'),' ms',2)+metric('RTF',group(tts,'rtf'),'',4),'かなを渡してから波形完成まで。文と声は共通でも、音声の長さは少し変わります。')+
 block('認識の正確さ','mio · 合成音声',metric('全文一致',group(asr,'matches'),' / 18',0,18,' 本')+metric('文字誤り率',asr.map(stat),'%',2,0,' pt'),'3種類の合成で各6文。実際の人の声での過去の評価は「実機の記録」へ。')+
 block('Wasm メモリ','処理別',metric('認識用（ASR）',asr.map(x=>x.extent/unit),' MiB',2)+metric('合成用（TTS）',tts.map(x=>x.extent/unit),' MiB',2),'認識用と合成用を別々に測った値です。音声ラボのメモリ増加量とは測定範囲が異なります。実機の空き容量は「実機の記録」へ。')
}
function grid(){
 const mode=$('gridType').value
 if(!stats&&!['flash','weights'].includes(mode))return
 const [calc,u,d,note]={
  flash:[(a,t)=>total([a,t])/unit,'MiB',2,'比較結果の容量設定を反映しています。赤いマスは16 MiBを超える構成です。'],
  weights:[(a,t)=>(ASR[a].bytes+TTS[t].bytes)/unit,'MiB',2,'認識モデルと音響モデルの重みのみ。読み・補助表は除きます。'],
  memory:[(a,t)=>(stats[a].extent+stats[t].extent)/unit,'MiB',2,'認識用と合成用の Wasm メモリを別々に測って足した値です。同時実行のピークや実機の値とは異なります。'],
  time:[(a,t)=>stats[a].ms+stats[t].ms,'ms',2,'認識18本の平均と合成6文の平均を合算。会話の待ち時間や対話モデルの処理は含みません。'],
  match:[(a,t)=>stats[a].records.filter(r=>r.voice===t&&!r.errors).length,'/ 6',0,'各列の合成モデルが発音した6文のうち、行の認識モデルが正しく聞き取った本数です。']
 }[mode]
 const values=keys.flatMap(k=>voices.map(t=>calc(k,t))),lo=Math.min(...values),hi=Math.max(...values)
 const cell=(k,t)=>{
  const value=calc(k,t),rank=(value-lo)/(hi-lo||1)
  const chosen=pair.map(([a,b],i)=>k===a&&b===t?tag(i):'').join('')
  const over=mode==='flash'&&value>16
  const paint=over?'#ffe4d9':'rgba(25,155,125,'+(.05+.29*(mode==='match'?rank:1-rank))+')'
  return '<td><button style="background-color:'+paint+'" class="cell '+(over?'error ':'')+(chosen?'selected '+(pair[0][0]===k&&pair[0][1]===t?'a':'b'):'')+'" data-a="'+k+'" data-t="'+t+'" aria-label="'+ASR[k].name+' '+TTS[t].name+' '+format(value,d)+' '+u+'">'+chosen+format(value,d)+' <small>'+u+'</small></button></td>'
 }
 $('grid').innerHTML='<table><thead><tr><th>ASR / TTS</th>'+voices.map(t=>'<th>'+TTS[t].name+'</th>').join('')+'</tr></thead><tbody>'+keys.map(k=>'<tr><th>'+ASR[k].name+'</th>'+voices.map(t=>cell(k,t)).join('')+'</tr>').join('')+'</tbody></table>'
 for(const btn of all('#grid button'))btn.disabled=busy
 $('gridNote').textContent=note
}
const field=(x)=>String(x).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
function detail(){
 if(!stats)return
 const filter=$('filter').value
 const runs=pair.map(([a])=>stats[a].records.filter(r=>!filter||r.voice===filter))
 $('totals').innerHTML=table(['ASR','全文一致','誤り / 文字','CER','平均'],pair.map(([k],i)=>{
   const s=stats[k]
   return [tag(i)+' '+ASR[k].name,s.matches+' / 18',s.errors+' / '+s.chars,format(stat(s))+'%',s.ms+' ms']
 }))
 $('rows').innerHTML=table(['入力と正解',...pair.map(([a],i)=>tag(i)+' '+ASR[a].name)],runs[0].map(({i,voice},j)=>[
  cases[i][0]+'<small>'+cases[i][1]+' · '+TTS[voice].name+'</small>',...runs.map(rows=>{
   const r=rows[j]
   return '<span class="'+(r.errors?'error':'')+'">'+field(r.heard||'（空）')+'</span><small>'+r.ms+' ms · '+(r.errors?'誤り '+r.errors+'字':'一致')+'</small>'
  })
 ]))
 $('speechRows').innerHTML=table(['入力',...pair.map(([,k],i)=>tag(i)+' '+TTS[k].name)],cases.map(([name],i)=>[name,...pair.map(([,k])=>{
   const r=stats[k].records[i]
   return r.ms+' ms<small>音声 '+format(r.duration/1000)+' 秒</small>'
 })]))
}
const historyData=[
 ['12',845,989,1621224,1613032,7.79,286],
 ['49',2,1704,1440680,1419304,8.53,251],
 ['9',1048,1180,1606172,1597980,8.53,228],
 ['46',2,1075,1446504,1425128,10.49,229]
]
function board(){
 const mark=k=>ASR[k].name+pair.map(([a],i)=>a===k?tag(i):'').join('')
 function reading(v,ram,err){return v.toLocaleString('ja')+' ms<small>PSRAM 最小空き '+mib(ram)+' MiB</small>'+(err?'<small class="error">かれれたべたい</small>':'')}
 $('historical').innerHTML=table(['ASR','カレー食べたい','おなかがすきました'],historyData.map(([k,u,v,x,y])=>[mark(k),reading(u,x,k==='9'),reading(v,y)]))
 $('fleurs').innerHTML=table(['ASR','読み上げの文字誤り率','短文の全文一致'],historyData.map(([k,,,,,cer,n])=>[mark(k),format(cer)+'%',n+' / 382']))
}
function render(){
 flash();board();grid()
 if(stats){metrics();detail()}
 $('source').textContent=local?'この端末の測定値':reference?'参考値 · Chrome '+reference.version.split('.')[0]+' / Linux x64':'参考値を読み込み中'
 $('source').classList.toggle('local',local)
 $('defaultStats').hidden=!local||!reference
 $('caption').textContent=local?'速度・メモリはブラウザで測定':'端末での測定は初回約48 MiB'
 $('csv').disabled=$('download').disabled=!stats
 $('filter').disabled=!stats
 const p=new URLSearchParams()
 pair.forEach(([a,t],i)=>p.set(labels[i],a+'-'+t))
 for(const id of ['extra','wake'])if(!$(id).checked)p.set(id,'0')
 history.replaceState(null,'','?'+p+'#'+page)
}
const error=e=>{$('error').hidden=!e;$('error').textContent=e||''}
function setBusy(active){
 busy=active
 for(const el of all('#configs select,#reset,#bench,#speak button,#sentence,#fileBtn,#again,#forget,#clips button,#grid button,#examples button,#mic'))el.disabled=active
}
function measure(data){
 if(busy)return Promise.reject(Error('ほかの処理が終わるまでお待ちください。'))
 error()
 const bench=data.cmd==='bench'
 const ids=bench?[...voices,...keys]:[...new Set(data.ids)]
 const worker=new Worker('./worker.mjs',{type:'module'})
 setBusy(true)
 $('status').hidden=false
 $('message').textContent='モデルを読み込んでいます…'
 $('progress').removeAttribute('value')
 return new Promise((resolve,reject)=>{
  abort=()=>reject(new DOMException('キャンセル','AbortError'))
  worker.onmessage=({data:r})=>{
   if(r.error)reject(Error(r.error))
   if(r.results)resolve(r.results)
   if(r.step){
    const index=ids.indexOf(r.id)
    $('progress').value=(index+r.n/r.total)/ids.length
    $('message').textContent=(index+1)+' / '+ids.length+'　'+(ASR[r.id]||TTS[r.id]).name+'　'+(r.n?'測定中 '+r.n+' / '+r.total:'準備中…')
   }
  }
  worker.onerror=e=>reject(Error(e.message||'このブラウザでは処理を開始できません。'))
  worker.postMessage({...data,ids})
 }).finally(()=>{
  worker.terminate();abort=null;setBusy(false);$('status').hidden=true
 })
}
$('cancel').onclick=()=>abort?.()
const handle=e=>{if(e.name!=='AbortError')error(e.message||String(e))}
const audio=initAudio({getPair:()=>pair,measure,handle,error,lock:active=>{
 setBusy(active);$('mic').disabled=false
}})
function open(name){
 if(!all('[data-page]').some(el=>el.dataset.page===name))name='summary'
 if(page==='try'&&name!==page){audio.leave();abort?.()}
 page=name
 for(const el of all('[data-page]'))el.setAttribute('aria-pressed',el.dataset.page===page)
 for(const el of all('[data-view]'))el.hidden=el.dataset.view!==page
 $('measure').hidden=['board','try'].includes(page)
 error();render()
}
for(const el of all('[data-page],[data-open]'))el.onclick=()=>{
 open(el.dataset.page||el.dataset.open)
 if(el.dataset.open)$('tabs').scrollIntoView({behavior:'smooth'})
}
function update(next){
 audio.changed(pair,next)
 pair=next
 selectors();render()
}
$('configs').onchange=()=>update([0,1].map(i=>[$('asr'+i).value,$('tts'+i).value]))
$('reset').onclick=()=>{
 $('extra').checked=$('wake').checked=true
 update([['12','kome'],['46','chibi']])
}
$('gridType').onchange=grid
$('grid').onclick=e=>{
 const btn=e.target.closest('button.cell')
 if(!btn||busy)return
 const next=pair.slice()
 next[+$('target').value]=[btn.dataset.a,btn.dataset.t]
 update(next)
 $('grid').querySelector('[data-a="'+btn.dataset.a+'"][data-t="'+btn.dataset.t+'"]').focus({preventScroll:true})
}
$('filter').onchange=detail
$('wake').onchange=$('extra').onchange=render
$('share').onclick=async()=>{
 try{await navigator.clipboard.writeText(location.href);$('share').textContent='コピーしました';setTimeout(()=>$('share').textContent='リンクをコピー',1900)}
 catch{prompt('この構成へのリンク',location.href)}
}
$('bench').onclick=async()=>{
 try{
  audio.stop()
  const measured=await measure({cmd:'bench',ids:keys})
  stats=measured;local=true;render()
 }catch(e){handle(e)}
}
$('defaultStats').onclick=()=>{if(reference){stats=reference.results;local=false;render()}}
const save=(body,mime,ext)=>{
 const link=document.createElement('a')
 link.download='stackchan-'+(local?'local':'reference')+'.'+ext
 link.href=URL.createObjectURL(new Blob([body],{type:mime}))
 link.click()
 setTimeout(()=>URL.revokeObjectURL(link.href),30000)
}
$('download').onclick=()=>save(JSON.stringify({source:local?navigator.userAgent:reference.version,configuration:pair,bytes:pair.map(parts),categories,cases,results:stats},null,2),'application/json','json')
$('csv').onclick=()=>{
 const rows=[['source','asr','tts','flash_est_B','asr_B','tts_B','asr_ms','tts_ms','asr_RTF','tts_RTF','asr_Wasm_B','tts_Wasm_B','matched_of_18','CER_pct','matched_voice_of_6','extra','wake']]
 for(const a of keys)for(const t of voices){
  const r=stats[a],s=stats[t]
  rows.push([local?'local':'Chrome '+reference.version,ASR[a].name,TTS[t].name,total([a,t]),ASR[a].bytes,TTS[t].bytes,r.ms,s.ms,r.rtf,s.rtf,r.extent,s.extent,r.matches,format(stat(r)),r.records.filter(x=>x.voice===t&&!x.errors).length,$('extra').checked,$('wake').checked])
 }
 save('\ufeff'+rows.map(row=>row.join(',')).join('\r\n'),'text/csv;charset=utf-8','csv')
}
open(location.hash.slice(1))
fetch('./reference.json').then(r=>r.json()).then(data=>{
 reference=data
 if(!local)stats=data.results
 render()
}).catch(()=>{error('参考値を読み込めませんでした。ページを再読み込みするか、この端末で測ってください。')})
