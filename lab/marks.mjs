// SPDX-License-Identifier: Apache-2.0
const icons={
 scatter:'<path d="M3 3v18h18"/><circle cx="8" cy="14" r="1.6"/><circle cx="12" cy="7" r="1.6"/><circle cx="18" cy="12" r="1.6"/>',
 play:'<path fill="currentColor" d="M6.5 4.8Q6.5 2.3 9 3.6L21 11q1.6 1 0 2L9 20.4q-2.5 1.3-2.5-1.2z" stroke="none"/>',
 stop:'<rect x="5" y="5" width="14" height="14" rx="3" fill="currentColor" stroke="none"/>',
 prev:'<path d="M5 5v14M19 5 8 12l11 7Z" fill="currentColor"/>',
 next:'<path d="M19 5v14M5 5l11 7-11 7Z" fill="currentColor"/>',
 waves:'<path d="M2 10v4m4-8v12m4-15v18m4-13v8m4-11v14m4-9v4"/>',
 mic:'<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0m-7 7v3m-3 0h6"/>',
 house:'<path d="M3 10 12 3l9 7v10H3Zm6 10v-7h6v7"/>',
 arrow:'<path d="m6 18 12-12M7 6h11v11"/>',
 go:'<path d="M4 12h16m-7-7 7 7-7 7"/>',
 moon:'<path d="M20 15.5A8.9 8.9 0 0 1 8.5 4 9 9 0 1 0 20 15.5Z"/>',
 sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1"/>',
 shuffle:'<path d="M3 6h2c6 0 7 12 12 12h4m-3-3 3 3-3 3M3 18h2q2 0 4-3m6-8q1-1 3-1h3m-3-3 3 3-3 3"/>',
 list:'<path d="M3 6h18M3 12h10M3 18h8m5-5 6 4-6 4z"/>',
 chart:'<path d="M4 20h16M6 16v-5m6 5V4m6 12V8" stroke-width="2.5"/>',
 upload:'<path d="M3 15v5h18v-5M12 15V3m-5 5 5-5 5 5"/>',
 sliders:'<path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2"/><circle cx="15" cy="17" r="2"/>',
 local:'<rect x="6" y="10" width="12" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',
 close:'<path d="m6 6 12 12M18 6 6 18"/>'
}
export function icon(k){
 return '<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'+icons[k]+'</svg>'
}
const art={
 sano:['#76569e','#ebe4ff','<path d="M21 5a12 12 0 1 0 6 17A12 12 0 0 1 21 5Z" fill="#bea6f7"/><path d="M24 7v8m-4-4h8"/>'],
 ralomi:['#236c75','#d5efed','<rect x="11" y="4" width="10" height="16" rx="5" fill="#80cfc7"/><path d="M6 14a10 10 0 0 0 20 0M16 24v4m-4 0h8"/>'],
 stack:['#287667','#c5e6d8','<rect x="4" y="5" width="24" height="19" rx="5" fill="currentColor"/><path d="M11 13v2m10-2v2m-7 2q2 3 4 0" stroke="white" stroke-width="2"/><path d="M10 27h12" stroke-width="3"/>'],
 mix:['#ae582b','#f9e0bd','<path d="m3 14 13-8 13 8-13 8z" fill="#f5ae5b"/><path d="m3 19 13 8 13-8M12 12l8 5m0-5-8 5"/>'],
 chibi:['#5274a4','#dfeaf8','<rect x="4" y="7" width="17" height="14" rx="5" fill="#92b6e8"/><path d="m16 23 5 4v-4q7 0 7-5t-6-6h-7q-6 0-6 5.5T16 23" fill="#fff"/><path d="M15 17h.1m6-.1h.1" stroke-width="3"/>'],
 mame:['#4d7c3f','#e1efc8','<path d="M27 5Q5 5 5 24q-1 4 5 3Q28 24 27 5Z" fill="#a3ca78"/><circle cx="12" cy="20" r="3.1" fill="#fbffe1"/><circle cx="20" cy="13" r="3.1" fill="#fbffe1"/>'],
 kome:['#b47420','#fff1bd','<path d="M4 16a5 5 0 0 1 4-6 5 5 0 0 1 7-4q6-2 8 4 6 1 5 6" fill="#fffdf3"/><path d="M4 16q1 9 12 10 11-1 12-10Z" fill="#eeb24d"/><path d="M11 27h10"/>'],
 awa:['#467b9f','#dceef4','<circle cx="12" cy="18" r="8" fill="#95cee5"/><circle cx="23" cy="9" r="4" fill="white"/><circle cx="24" cy="24" r="2.5" fill="white"/><path d="M8 18q0-3 3-4" stroke="white"/>'],
 tsubu:['#9066a6','#f0e4f7','<path d="M13 4Q6 15 6 19a8 8 0 0 0 16 0q0-5-9-15Z" fill="#c3a0d8"/><path d="M10 18q0 4 4 5" stroke="white"/><path d="M24 5v7m-3-3.5h6"/>'],
 koyori:['#ab4e67','#ffe2e8','<path d="M16 15C2-2-1 25 13 18l3-3c14 18 17-9 4-3Zm0 1-7 10m7-10 6 10" fill="#f4a3b2"/><circle cx="16" cy="15" r="3" fill="#fff2db"/>']
}
export function glyph(k){
 const [fg,bg,path]=art[k]
 return '<span class="glyph" style="--fg:'+fg+';--bg:'+bg+'"><svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+path+'</svg></span>'
}
