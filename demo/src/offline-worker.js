// SPDX-License-Identifier: Apache-2.0
// ASSETS and VERSION are generated from the finished build. Only this room's
// static resources are cached. Requests with user data are never added.
const root = self.registration.scope
const prefix = 'stackchan-room:' + new URL(root).pathname + ':'
const key = prefix + VERSION
const url = name => new URL(name,root).href
self.addEventListener('install', event => {event.waitUntil((async () => {
  const cache = await caches.open(key)
  try{
    const entries=Object.entries(ASSETS)
    async function take(){
      while(entries.length){
        const [name,expected]=entries.shift()
        const request=new Request(url(name),{cache:'reload',mode:'same-origin',credentials:'omit'})
        const response=await fetch(request)
        if(!response.ok||response.redirected)throw Error('Unavailable '+name)
        const bytes=await response.clone().arrayBuffer()
        const digest=await crypto.subtle.digest('SHA-256',bytes)
        const hex=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('')
        if(hex!==expected)throw Error('Version mismatch '+name)
        await cache.put(request,response)
      }
    }
    const jobs=await Promise.allSettled([take(),take(),take()])
    if(jobs.some(job=>job.status==='rejected'))throw Error('Incomplete room')
  }catch(err){await caches.delete(key);throw err}
})())})
self.addEventListener('activate',event=>{event.waitUntil((async()=>{
  for(const name of await caches.keys())if(name.startsWith(prefix)&&name!==key)await caches.delete(name)
  await self.clients.claim()
})())})
self.addEventListener('fetch',event=>{
  const req=event.request
  if(req.method!=='GET'||!req.url.startsWith(root)||req.headers.has('Range'))return
  const path=new URL(req.url).pathname.slice(new URL(root).pathname.length)||'index.html'
  if(!Object.hasOwn(ASSETS,path))return
  event.respondWith((async()=>{
    const resource=await caches.match(url(path),{cacheName:key,ignoreVary:true})
    return resource||fetch(req)
  })())
})
