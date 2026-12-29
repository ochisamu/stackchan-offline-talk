// SPDX-License-Identifier: Apache-2.0
// Set ROOM_URL for a deployed instance. This test never uses a real microphone.
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const root=process.env.ROOM_URL||'http://127.0.0.1:8000/'
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--enable-unsafe-swiftshader','--use-fake-device-for-media-stream']})
 try {
  const page=await browser.newPage({viewport:{width:393,height:820}})
  const requests=[], errors=[]
  page.on('request',r=>requests.push(r))
  page.on('pageerror',e=>errors.push(e.message))
  await page.addInitScript(()=>{
   const get=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices)
   navigator.mediaDevices.getUserMedia=async opts=>{
    if(!window.allow)throw new DOMException('test','NotAllowedError')
    return window.streamForTest=await get(opts)
   }
  })
  await page.goto(root)
  const state=key=>page.waitForSelector('[data-state="'+key+'"]',{state:'attached'})
  await page.waitForSelector('#talk:enabled')
  await page.click('#talk')
  await page.waitForSelector('form:not([hidden])')
  await page.click('#back')
  await page.evaluate(()=>{window.allow=true})
  await page.context().grantPermissions(['microphone'],{origin:new URL(root).origin})
  await page.mouse.click(194,362)
  await state('listen')
  assert.equal(await page.evaluate(()=>streamForTest.active),true)
  await page.click('#talk')
  assert.equal(await page.evaluate(()=>streamForTest.active),false)
  await page.click('#hands');await state('wake');await page.click('#hands')
  assert.equal(await page.evaluate(()=>streamForTest.active),false)
  await page.click('#type');await page.fill('form input','こんにちは')
  await page.click('#send');await state('talk')
  assert.match(await page.textContent('#words'),/こんにちわ/)
  assert.ok(requests.every(r=>r.method()==='GET'&&r.url().startsWith(root)))
  assert.deepEqual(errors,[])
  console.log('OK',await page.textContent('#stats'))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
