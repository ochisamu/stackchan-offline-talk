// SPDX-License-Identifier: Apache-2.0
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try{
  const url=process.env.ROOM_URL||'http://127.0.0.1:8046/demo/'
  const page=await browser.newPage({viewport:{width:390,height:810}})
  const errors=[],requests=[]
  page.on('pageerror',e=>errors.push(e.message))
  page.on('console',m=>{if(m.type()==='error')console.warn(m.text().slice(0,120))})
  page.on('request',r=>{if(r.url().startsWith('http'))requests.push(r.url())})
  if(url.startsWith('file:'))await page.context().setOffline(true)
  // Only the reading should cross the boundary to the language model.
  await page.addInitScript(()=>{
   const send=Worker.prototype.postMessage
   window.turns=[]
   Worker.prototype.postMessage=function(data,...args){
    if(data?.cmd==='text')window.turns.push(data.q)
    return send.call(this,data,...args)
   }
  })
  await page.goto(url);await page.waitForSelector('#talk:enabled')
  const state=s=>page.waitForSelector('[data-state="'+s+'"]',{state:'attached',timeout:12000})
  const text=page.locator('#message'),kana=page.locator('#readingKana')
  const check=async (sentence,expected)=>{
   await text.fill(sentence)
   await page.waitForFunction(expected=>document.querySelector('#readingKana').value===expected,expected,{timeout:2000})
  }
  const snap=async name=>{if(process.env.SNAP)await page.screenshot({path:process.env.SNAP+name+'.png'})}
  await page.click('#type')
  for(const pair of [
   ['お腹が空きました','おなかがすきました'],['３時に起こして','さんじにおこして'],
   ['お腹が空いた','おなかがすいた'],['席が空いた','せきがあいた'],['空を見る','そらをみる'],['今日は何曜日？','きょうはなんようび'],
   ['体調が悪いです','たいちょうがわるいです'],['カレーが食べたい！','かれーがたべたい'],
   ['今日は雨ですね。','きょうはあめですね']
  ])await check(...pair)
  await snap('input')
  await text.fill('𪚥');await page.click('#send')
  assert.ok(await page.isVisible('form'))
  assert.match(await page.textContent('#hint'),/読み/)
  await text.fill('東京'.repeat(29));await page.click('#send')
  assert.match(await page.textContent('#hint'),/80/)
  await text.fill('　');await page.click('#send')
  assert.ok(await page.isVisible('form'))
  await text.fill('大阪');await text.dispatchEvent('compositionstart')
  await text.press('Enter')
  assert.equal(await page.evaluate(()=>turns.length),0)
  await text.dispatchEvent('compositionend')
  await check('面接が不安…','めんせつがふあん')
  await text.press('Enter');await state('talk')
  assert.equal(await page.textContent('#user'),'面接が不安…')
  console.log('reply',await page.textContent('#words'));await snap('reply')
  await page.waitForSelector('#talk:not(.active)')
  await page.click('#type');await page.getByRole('button',{name:'うん、お願い'}).click()
  await state('talk');assert.match(await page.textContent('#words'),/じこしょうかい/)
  await page.click('#talk');await page.click('#history')
  const transcript=await page.textContent('#transcript')
  assert.match(transcript,/面接が不安…/);assert.match(transcript,/うん、お願い/)
  await snap('log')
  await page.click('#erase');await page.click('#type')
  await check('猫が好き😊','ねこがすき')
  await kana.fill('イヌガスキ');await kana.press('Enter');await state('talk')
  assert.equal(await page.textContent('#user'),'猫が好き😊')
  await page.click('#talk');await page.click('#type')
  await page.getByRole('button',{name:'僕の好きな動物は？'}).click()
  await state('talk')
  const result=await page.evaluate(()=>turns)
  console.log('readings',result,'memory',await page.textContent('#words'))
  assert.deepEqual(result,['めんせつがふあん','うんおねがい','いぬがすき','ぼくのすきなどうぶつは'])
  assert.match(await page.textContent('#words'),/いぬ/)
  await page.click('#talk');await page.click('#type')
  await check('コンニチハ！','こんにちは')
  assert.ok(await page.isHidden('#reading'))
  assert.ok(requests.every(u=>!url.startsWith('file:')&&new URL(u).origin===new URL(url).origin))
  assert.deepEqual(errors,[])
  console.log('OK',await page.title())
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
