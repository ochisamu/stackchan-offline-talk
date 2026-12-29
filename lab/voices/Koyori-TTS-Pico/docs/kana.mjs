// SPDX-License-Identifier: Apache-2.0
// Koyori-TTS Pico. Phonetic kana to the exact KYR4 context features.
const phones = 'I N U _ a b by ch d e f g gy h hy i j k ky m my n ny o p py q r ry s sh t ts u w y z'.split(' ');
const kana = new Map();
const rows = ['あいうえお','かきくけこ','さしすせそ','たちつてと','なにぬねの',
  'はひふへほ','まみむめも','らりるれろ','がぎぐげご','ざじずぜぞ','だぢづでど',
  'ばびぶべぼ','ぱぴぷぺぽ','や_ゆ_よ','わ___を'];
rows.forEach((row,i)=>[...row].forEach((ch,j)=>{
  if (ch !== '_') kana.set(ch, [' k s t n h m r g z d b p y w'.split(' ')[i], 'aiueo'[j]]);
}));
for (const [ch,pair] of Object.entries({し:'sh i',ち:'ch i',つ:'ts u',じ:'j i',ぢ:'j i',づ:'z u',
  ふ:'f u',を:' o',ん:' N',っ:' q'})) kana.set(ch,pair.split(' '));
[...'きぎしじちにひみりびぴ'].forEach((ch,i)=>[...'ゃゅょ'].forEach((v,j)=>
  kana.set(ch+v,['ky gy sh j ch ny hy my ry by py'.split(' ')[i],'auo'[j]])));
for (const [ch,c] of Object.entries({ふ:'f',う:'w',て:'t',で:'d',し:'sh',ち:'ch',じ:'j'}))
  [...'ぁぃぅぇぉ'].forEach((v,i)=>kana.set(ch+v,[c,'aiueo'[i]]));

const voiceless = new Set([3,7,10,13,14,17,18,24,25,26,29,30,31,32]);
const compact = p => p===1 ? 0 : p-2;
export function readKana(input) {
  const text=input.normalize('NFKC').replace(/[ァ-ヶ]/g,c=>String.fromCharCode(c.charCodeAt(0)-96))
    .replace(/\r\n?/g,'\n')+'。';
  if (text.length>161) throw Error('160文字以内にしてください。');
  const seq=[];
  let group=[],mora=[],peak=null;
  function phrase() {
    if (mora.length) group.push({part:mora,top:peak??mora.length});
    mora=[]; peak=null;
  }
  const pause=()=>seq.push({p:3,pos:0,offset:0,remain:0,question:false});
  for (let i=0;i<text.length;i++) {
    const ch=text[i];
    if (ch==='↓') {
      if (!mora.length || peak!==null) throw Error('↓ はかなの直後に、ひと区切りにつき1回だけ置けます。');
      peak=mora.length;
    } else if ('| 、。!?,.\n\t'.includes(ch)) {
      phrase();
      if (!group.length || '| \t'.includes(ch)) continue;
      pause();
      group.forEach(({part,top},g)=>part.forEach((pair,j)=>{
        for (const ph of pair) if (ph) seq.push({p:phones.indexOf(ph),pos:j+1,offset:j+1-top,
          remain:part.length-j,question:ch==='?' && g===group.length-1});
      }));
      group=[];
    } else if (ch==='ー' && mora.length && 'aiueo'.includes(mora.at(-1)[1])) {
      mora.push(['',mora.at(-1)[1]]);
    } else if (kana.has(text.slice(i,i+2))) {
      mora.push(kana.get(text.slice(i,i+2))); i++;
    } else if (kana.has(ch)) {
      mora.push(kana.get(ch));
    } else {
      throw Error('「'+ch+'」は読めません。発音どおりのひらがなかカタカナで入力してください。');
    }
  }
  if (!seq.length) throw Error('読み上げるかなを入力してください。');
  pause();
  return seq.map(({p,pos,offset,remain,question},i)=>{
    let a=i-1, b=i+1;
    while(a>=0 && seq[a].p!==3) a--;
    while(b<seq.length && seq[b].p!==3) b++;
    const left=seq[i-1]?.p??3, right=seq[i+1]?.p??3;
    const vowel=[4,9,15,23,33].includes(p);
    const devoiced=[15,33].includes(p) && voiceless.has(left) && voiceless.has(right);
    const high=(pos>1 && offset<=0)||(pos===1 && offset===0);
    const features=[(i-a)/(b-a)*2-1,i/seq.length*2-1,
      Math.max(0,1-(i-a-1)/5),Math.max(0,1-(b-i-1)/5),
      +high,+(offset===0),+(offset===1),+(pos===1),+(remain===1),+question,
      +vowel,+devoiced,+(left===p && vowel),+(p===right && vowel)];
    return {ids:[left,p,right].map(compact),features};
  });
}
