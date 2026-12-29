// SPDX-License-Identifier: Apache-2.0
export const ASR={
 ralomi:{name:'Ralomi',note:'990k · W16A16',bytes:4334768},
 '12':{name:'12層',note:'Q3 · フル',bytes:8287216,depth:12},
 '49':{name:'4＋9層',note:'Q4 · 再判定',bytes:8372992,depth:4},
 '9':{name:'9層',note:'Q4 · 蒸留',bytes:8033392,depth:9},
 '46':{name:'4＋6層',note:'Q4 · 再判定',bytes:5858160,depth:4},
 '6':{name:'6層',note:'Q4 · 前半',bytes:5518576,depth:6},
 '4':{name:'4層',note:'Q4 · 蒸留',bytes:3842032,depth:4}
}
export const TTS={
 kome:{name:'kome-30k',note:'純kome · 試作113',bytes:97952},
 hybrid:{name:'mame × chibi',note:'ハイブリッド · v0.9',bytes:844944},
 chibi:{name:'chibi-tts',note:'蒸留版 · v0.6',bytes:2248384}
}
export const cases=[
 ['こんにちは','こんにちわ'],['カレー食べたい','かれーたべたい'],
 ['今日は疲れました','きょうわつかれました'],['体調が悪いです','たいちょうがわるいです'],
 ['お腹が空きました','おなかがすきました'],['明日も一緒に遊ぼうね','あしたもいっしょにあそぼうね']
]
export function normalize(x){
 return x.normalize('NFKC').replace(/[ァ-ヶ]/g,c=>String.fromCharCode(c.charCodeAt(0)-96)).replace(/[^ぁ-ゖー]/gu,'')
}
export function edit(a,b){
 let d=Array.from({length:b.length+1},(_,i)=>i)
 for(let i=0;i<a.length;i++){
  const r=[i+1]
  for(let j=0;j<b.length;j++)r.push(Math.min(d[j+1]+1,r[j]+1,d[j]+(a[i]!==b[j])))
  d=r
 }
 return d[b.length]
}
export const median=xs=>{const a=[...xs].sort((a,b)=>a-b);return (a[a.length>>1]+a[(a.length-1)>>1])/2}
export const mean=a=>a.reduce((s,t)=>s+t,0)/a.length
export const r2=v=>Math.round(v*100)/100
export function resample(pcm){
 // Average over a 1.5-sample window, 24 kHz to 16 kHz; keep a constant
 // short lead-in and tail for every model. 240 ms at either end.
 const dst=new Float32Array(Math.floor(pcm.length*2/3)+7680)
 for(let j=0;j<dst.length-7680;j++){
  const i=Math.floor(j*1.5)
  dst[j+3840]=(j&1?pcm[i]+2*pcm[i+1]:2*pcm[i]+pcm[i+1])/98304
 }
 return dst
}
