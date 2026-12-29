// SPDX-License-Identifier: Apache-2.0
import {voices} from '../catalog.mjs'
import {recognizers} from '../ranking.mjs'
import {release} from '../releases.mjs'

for(const [target,items] of [['ttsDates',voices],['asrDates',recognizers]]){
 const body=document.getElementById(target)
 for(const v of [...items].sort((a,b)=>release(b.id).epoch-release(a.id).epoch)){
  const {date,url,label}=release(v.id)
  const tr=document.createElement('tr'),source=document.createElement('a')
  source.href=url
  source.textContent=label+' ↗'
  source.setAttribute('aria-label',v.name+' の出典 '+label)
  for(const value of [v.name,date,source]){
   const td=document.createElement('td')
   td.append(value)
   tr.append(td)
  }
  body.append(tr)
 }
}
