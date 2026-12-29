// SPDX-License-Identifier: Apache-2.0
export async function offline(){
  const btn=document.querySelector('#save'),note=document.querySelector('#stored')
  const root=new URL('./',location.href).href
  const prefix='stackchan-room:'+new URL(root).pathname+':'
  const workerURL=new URL('offline.js',root).href
  const sw=navigator.serviceWorker
  let reg
  if(!sw||!window.isSecureContext||!('caches' in window))return
  function status(msg){
    btn.disabled=false
    btn.textContent=reg?'保存を解除':'この端末に保存'
    note.textContent=msg||(reg?'オフラインでもこの部屋で話せます。':'約17 MB。部屋とモデルだけを保存します。')
  }
  try{
    reg=await sw.getRegistration(root)
    if(reg?.scope!==root)reg=null
    if(reg&&![reg.active,reg.installing,reg.waiting].some(s=>s?.scriptURL===workerURL))return
    if(reg&&!(await caches.keys()).some(k=>k.startsWith(prefix))){
      await reg.unregister();reg=null
    }
    status();document.querySelector('#offline').hidden=false
  }catch{return}
  btn.onclick=async()=>{
    btn.disabled=true
    if(reg){
      try{
        await reg.unregister()
        for(const k of await caches.keys())if(k.startsWith(prefix))await caches.delete(k)
        reg=null;status('オフライン用のデータを削除しました。')
      }catch{status('解除できませんでした。もう一度お試しください。')}
      return
    }
    note.textContent='部屋と音声モデルを保存しています…'
    try{
      const r=await sw.register(workerURL,{scope:root,updateViaCache:'none'})
      const w=r.installing||r.waiting||r.active
      if(!w)throw Error()
      await new Promise((resolve,reject)=>{
        const check=()=>{
          if(w.state==='activated'||w.state==='installed')resolve()
          if(w.state==='redundant')reject(Error())
        }
        w.addEventListener('statechange',check)
        check()
      })
      reg=r;status()
    }catch{status('保存できませんでした。通信状態と端末の空き容量をご確認ください。')}
  }
}
