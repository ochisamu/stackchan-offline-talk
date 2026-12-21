import fs from 'node:fs';
import {createYomi} from '../lexibit-runtime/lexibit.mjs';
import {lexibitToLayer1} from '../lexibit-runtime/bridge.mjs';
import {layer1} from '../layer1.mjs';
const f=fs.readFileSync,phone=JSON.parse(f('../phones.json'));
const a=await createYomi({wasm:f('../lexibit-runtime/lexibit.wasm'),dictionary:f('../dictionary.lyx'),model:f('../lexibit-runtime/lexibit-yomi-fast.lbq'),relaxed:false});
const corpus=f(process.argv[2],'utf8').trim().split('\n').map(x=>JSON.parse(x).text);
let skipped=0;let rows=[];
for(let i=Number(process.argv[3]);i<corpus.length;i+=4){
 let s=corpus[i]
 try{
 let y=a.read(s), b=lexibitToLayer1(y,s,layer1);
 let data=b.symbols.map((x,i)=>{if(phone.indexOf(x)<0)throw Error(x);return phone.indexOf(x)*4+b.pitch[i]});
 if(data.length>3)rows.push(Buffer.from(data).toString('hex'));
 } catch(e) {skipped++}
}
fs.writeFileSync('teacher'+process.argv[3]+'.txt',rows.join('\n')+'\n');console.log('teacher',rows.length,skipped)
