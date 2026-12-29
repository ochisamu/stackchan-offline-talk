// SPDX-License-Identifier: Apache-2.0
import {bench,create} from './engine.mjs'
const post=d=>self.postMessage(d)
self.onmessage=async({data:d})=>{
 try{
  if(d.cmd==='bench'){
   const results=await bench(d.ids,(id,n,total)=>post({step:true,id,n,total}))
   post({results})
  }else{
   const results={}
   for(const id of d.ids){
    post({step:true,id,n:0,total:1})
    const run=await create(id)
    results[id]=run(d.input)
   }
   post({results})
  }
 }catch(err){post({error:err.message})}
}
