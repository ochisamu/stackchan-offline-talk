// SPDX-License-Identifier: Apache-2.0
const {chromium}=require('playwright')
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.CHROME})
 try{
  const p=await b.newPage()
  await p.setContent(`<style>body{margin:0}svg{width:100%}</style>
   <svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
   <rect width="100" height="100" rx="22" fill="#1b524c"/>
   <rect x="20" y="76" width="60" height="10" rx="5" fill="#112733"/>
   <rect x="10" y="13" width="80" height="65" rx="12" fill="#fff1d4"/>
   <rect x="14" y="17" width="72" height="57" rx="9" fill="#121c2a"/>
   <path d="M34 37v7m32-7v7M44 53q6 6 12 0" stroke="#fffbed" stroke-width="5" fill="none" stroke-linecap="round"/>
   <path d="M24 49h4m44 0h4" stroke="#ffa98f" stroke-width="3" stroke-linecap="round"/>
   </svg>`)
  for(let width of [192,512]){
   await p.setViewportSize({width,height:width})
   await p.screenshot({path:__dirname+'/icon-'+width+'.png',omitBackground:true})
  }
 }finally{await b.close()}
})()
