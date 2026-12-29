// SPDX-License-Identifier: Apache-2.0
// Run on Node 22 with the published files. No microphone or network required.
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {create} from '../engine.mjs'
import {resample} from '../core.mjs'

globalThis.fetch=async url=>new Response(await readFile(url))
const recognize=await create('ralomi')
const speak=await create('kome')
const phrase=resample(speak('こんにちわ').value)
const greeting=recognize(phrase).value
assert.equal(greeting,'こんにちわ')
const long=new Float32Array(12*16000)
for(let i=0;i<4;i++)long.set(phrase,3*16000*i)
const turns=recognize(long).value
assert.equal(turns.match(/にちわ/g)?.length,4)
assert.equal(recognize(long.fill(0)).value,'')
assert.equal(recognize(phrase).value,greeting)
assert.throws(()=>recognize(new Float32Array(long.length+1)),/12秒/)
console.log('PASS Ralomi, short → 12 s → silence → short')
