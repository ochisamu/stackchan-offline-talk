// SPDX-License-Identifier: Apache-2.0
// Bytes refer to the distributed acoustic data (see src/VOICES.md).
export const groups=[
 ['stack','kome-30k','実機版','mio',[['kome','純 kome',97952]]],
 ['mix','mame × chibi','実機版','mio',[['hybrid','ハイブリッド',844944]]],
 ['chibi','chibi-tts','','mio',[['chibi','蒸留版',2248384],['original','原版',3100096]]],
 ['mame','mame-tts','','mio',[['mame','日本語',201735]]],
 ['kome','kome-tts','','mio',[['min','min',15808],['k30','30k',30368],['full','標準',58948]]],
 ['awa','awa-tts','','専用音声',[['awa','2 KB',2016],['awa754','754 B',754],['awa500','500 B',500],['awa252','252 B',252]]],
 ['tsubu','tsubu-tts','','ささやき',[['tsubu','ささやき',505]]],
 ['koyori','Koyori-TTS','','Koyori',[['nano','Nano',166953],['pico','Pico',996],['zero','Zero',28283]]],
 ['sano','sanoTTS-jp','v4','つくよみちゃん',[['sano','INT8',654032]]]
]
export const voices=groups.flatMap(([icon,title,note,speaker,variants])=>variants.map(([id,variant,bytes])=>({
 icon,id,title,variant,bytes,speaker,note,name:title+(variants.length>1?' '+variant:note?' '+note:'')
})))
export const lookup=id=>voices.find(v=>v.id===id)
export const bytes=n=>n>=1e6?(n/1e6).toFixed(2)+' MB':n>=1000?(n/1000).toFixed(n>=100?1:2)+' KB':n+' B'
export const phrases=['今日はいい天気だね','カレー食べたい','明日も一緒に遊ぼうね','お腹が空きました','おはようございます','今日は疲れました','体調が悪いです','スタックチャンです、よろしくね']
