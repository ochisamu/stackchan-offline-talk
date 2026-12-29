// SPDX-License-Identifier: Apache-2.0
const fs=require('node:fs')
const {chromium}=require('playwright')
async function main(){
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome'})
 try{
  const page=await browser.newPage()
  await page.goto(process.argv[2]||'http://127.0.0.1:8047/lab/')
  const results=await page.evaluate(()=>new Promise((resolve,reject)=>{
   const w=new Worker('./worker.mjs',{type:'module'})
   w.onmessage=({data:d})=>{if(d.error)reject(Error(d.error));if(d.results)resolve(d.results)}
   w.onerror=e=>reject(Error(e.message))
   w.postMessage({cmd:'bench',ids:['12','ralomi','49','9','46','6','4']})
  }))
  const data={version:browser.version(),arch:process.platform+' '+process.arch,results}
  fs.writeFileSync(process.argv[3]||'reference.json',JSON.stringify(data,null,1)+'\n')
  for(const [id,v] of Object.entries(results))console.log(id,v.ms,v.rtf,v.matches,v.errors,v.chars,v.extent)
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
