// SPDX-License-Identifier: Apache-2.0
// Upstream projects are distinct from the release record for our configuration.
import {release} from './releases.mjs'
import {lookup} from './catalog.mjs'
import {ASR} from './core.mjs'

const gh='https://github.com/',hf='https://huggingface.co/'
const repo=path=>[path,gh+path]
const chibi=['Simulacra, Inc. · chibi-tts',hf+'simulacra-inc/chibi-tts']
const ailog=['あいろぐさん（Corvelis）· chibi-tts-esp32',gh+'Corvelis/chibi-tts-esp32']
const mame=repo('shunmoridev/mame-tts'),kome=repo('satoru-net/kome-tts')
const lexi=['sizumita · LexiBit-Yomi',hf+'sizumita/lexibit-yomi']
const awa=repo('sizumita/awa-tts')
const asr=['Simulacra, Inc. · chibi-asr',hf+'simulacra-inc/chibi-asr']
const labTts='conditions.html#tts'
// A badge refers to this project's modified model/configuration, not the upstream work.
const adaptations=new Set(['4','6','9','46','49','12','kome','hybrid','chibi'])
export const isAdaptation=id=>adaptations.has(String(id))
export function markAdaptation(el,id){
 if(!isAdaptation(id))return
 const label=document.createElement('span')
 label.className='unofficial modelEdition'
 label.textContent='非公式版'
 el.prepend(label)
}
const list={}
function add(id,original,description,more=[],terms=labTts){
 const voice=lookup(id)
 const name=voice?.name||(id==='ralomi'?'Ralomi':('chibi-asr '+ASR[id].name))
 list[id]={id,name,original,description,more,terms}
}
add('kome',kome,'スタックチャン向けに kome-30k の構成で chibi-tts の mio を教師に再蒸留し、ESP32-S3 用の推論処理をブラウザに移植しました。',[chibi,lexi,repo('kyoro/kome-tts-esp32'),repo('kyoro/awa-tts-esp32')])
add('hybrid',mame,'mame-tts のエンコーダーと、あいろぐさんの蒸留版をもとにしたデコーダーを組み合わせ、mio で再蒸留した実機版です。',[chibi,ailog,lexi])
add('chibi',chibi,'あいろぐさんの chibi-tts-esp32 を参考に mio を蒸留し、実機版の推論処理を WebAssembly に移植しました。',[ailog,repo('simulacra-inc/chibi-tts'),lexi])
add('original',chibi,'原版の INT4 モデルから mio を選び、chibi-runtime で合成します。音素の入力には mame-tts の処理を使います。',[repo('simulacra-inc/chibi-tts'),repo('simulacra-inc/chibi-runtime'),mame])
add('mame',mame,'公開されている日本語の音響モデルから mio を選び、公式の JavaScript 実装で合成します。')
for(const [id,variant] of [['min','min'],['k30','30k'],['full','標準']]){
 add(id,kome,'kome-tts の'+variant+'版の音響データを、配布元のスタンドアロン版で読み込んでいます。')
}
for(const id of ['awa','awa754','awa500','awa252']){
 add(id,awa,'awa-tts の日本語モデル（'+lookup(id).variant+'）と配布元の WebAssembly を使い、カタカナの読みから合成します。')
}
add('tsubu',repo('852wa/tsubu-tts'),'505 B のささやき声のモデルを使い、配布元の JavaScript をモジュールとして読み込めるようにしました。')
for(const [id,description] of [
 ['nano','ブラウザ版の WebAssembly を取り出し、かなを直接渡しています。'],
 ['pico','配布元の JavaScript エンジンに 996 B のモデルを渡しています。'],
 ['zero','マイコン用の C 実装を WebAssembly に移植し、16 kHz の波形を出力します。']
]){
 const name='Koyori-TTS-'+lookup(id).variant
 add(id,repo('yossy79/'+name),description+'話者は Koyori です。',[
  ['Koyori Model License','voices/'+name+'/LICENSE-model.md'],
  ['Koyori Voice Terms','voices/'+name+'/speakers/koyori/NOTICE.md']
 ],'conditions.html#koyori')
}
add('sano',repo('ayutaz/sanoTTS-jp'),'v4 の公開 INT8 モデルと C 実装を使用。つくよみちゃん（CV.夢前黎）の声で合成します。',[
 ['つくよみちゃんコーパス（© 夢前黎）','https://tyc.rei-yumesaki.net/material/corpus/'],
 ['学習素材とクレジット','voices/sanoTTS-jp/README.md'],
 ['モデルの利用条件','voices/sanoTTS-jp/LICENSE-MODEL.md']
],'conditions.html#sano')
for(const [id,description] of [
 ['4','蒸留した4層モデルだけを取り出した構成です。'],
 ['6','実機向けの組み合わせから前半6層を切り出しました。'],
 ['9','前半6層を固定し、後半3層を蒸留した試作モデルです。'],
 ['46','4層で先に認識し、長さや確信度に応じて6層で再判定する実機向けの構成です。'],
 ['49','4層で先に認識し、必要に応じて9層で再判定する試作構成です。'],
 ['12','12層のエンコーダーを3ビットに量子化し、かな CTC で直接認識する実機向けの構成です。']
]){
 add(id,asr,description+'推論処理は nnn112358 さんの C++ 移植をもとにしています。',[
  repo('simulacra-inc/chibi-asr'),repo('nnn112358/Chibi-ASR_for_M5CoreP4X'),
  ['使用データと変更点','../demo/licenses/chibi-asr-NOTICE.md']
 ],'conditions.html#asr')
}
add('ralomi',['ayousanz · Ralomi',hf+'ayousanz/ralomi'],'ESP32-S3 向け stream100 の重みを使い、計算部分を WebAssembly に移植しました。',[
 ['ESP32-S3 版のモデルとコード',hf+'ayousanz/ralomi/tree/2f9f750bea1009a6766b93a1e03318213245a2f6/esp32s3'],
 ['旧実機版の認識処理',gh+'ochisamu/stackchan-offline-talk/tree/v0.4.0/ralomi']
],'conditions.html#ralomi')

export const sourceFor=id=>list[id]
export function referenceLink([label,href]){
 const a=document.createElement('a')
 a.textContent=label+'\u00a0↗'
 a.href=href
 a.target='_blank'
 a.rel='noopener noreferrer'
 return a
}
export function referenceButton(id,label='出典'){
 const button=document.createElement('button')
 button.type='button'
 button.className='refButton'
 button.textContent=label
 button.dataset.ref=id
 button.setAttribute('aria-label',list[id].name+' の出典')
 button.setAttribute('aria-haspopup','dialog')
 button.onclick=()=>openReference(id)
 return button
}
function openReference(id){
 const v=list[id],published=release(id)
 const sheet=document.createElement('dialog')
 sheet.id='refSheet'
 sheet.setAttribute('aria-labelledby','refName')
 sheet.innerHTML='<div class="refHeader"><small>モデルの出典</small><button type="button" aria-label="出典を閉じる" autofocus>×</button></div><h2 id="refName"></h2><div class="upstream"></div><p class="refNote"></p><div class="related"></div><div class="refFoot"></div><p class="disclosure">個人制作の非公式デモです。処理時間やメモリはこのラボの実装で測っています。</p>'
 sheet.querySelector('#refName').textContent=v.name
 sheet.querySelector('.upstream').append(referenceLink(v.original))
 if(isAdaptation(id)){
  sheet.querySelector('.refHeader small').textContent='スタックチャン向けの非公式版'
  sheet.querySelector('.upstream').prepend('原作　')
 }
 sheet.querySelector('.refNote').textContent=v.description
 const related=sheet.querySelector('.related')
 if(v.more.length){
  const title=document.createElement('h3')
  title.textContent='関連するモデル・実装・資料'
  related.append(title,...v.more.map(referenceLink))
 }
 sheet.querySelector('.refFoot').append(
  referenceLink([published.date+' · '+published.label,published.url]),
  referenceLink(['クレジットと利用条件',v.terms]))
 sheet.querySelector('button').onclick=()=>sheet.close()
 sheet.onclose=()=>sheet.remove()
 document.body.append(sheet)
 sheet.showModal()
}
