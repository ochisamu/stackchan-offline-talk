// SPDX-License-Identifier: Apache-2.0
import {voices} from '../catalog.mjs'
import {recognizers} from '../ranking.mjs?edition=1'
import {release} from '../releases.mjs'
import {markAdaptation,sourceFor,referenceLink,referenceButton} from '../references.mjs?edition=1'

for(const [target,items] of [['ttsDates',voices],['asrDates',recognizers]]){
 const body=document.getElementById(target)
 for(const v of [...items].sort((a,b)=>release(b.id).epoch-release(a.id).epoch)){
  const {date,url,label}=release(v.id)
  const tr=body.insertRow(),model=tr.insertCell(),record=referenceLink([date,url])
  record.setAttribute('aria-label',v.name+' の公開日 '+date+' '+label)
  const title=document.createElement('strong')
  title.textContent=v.name
  markAdaptation(model,v.id)
  model.append(title,referenceLink(sourceFor(v.id).original))
  tr.insertCell().append(record)
  tr.insertCell().append(referenceButton(v.id))
 }
}
