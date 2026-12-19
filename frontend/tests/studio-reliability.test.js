import test from 'node:test'
import assert from 'node:assert/strict'
import { ref } from 'vue'
import { readDraft, saveDraft, readPending, savePending } from '../src/useDraft.js'
import { createWorksState } from '../src/useWorks.js'
import { galleryPreview, handlePreviewError, mergeSnapshot } from '../src/catalog.js'
import { jsonRequest } from '../src/api.js'

const storage=()=>{
  const data=new Map()
  return {getItem:k=>data.get(k)??null,setItem:(k,v)=>data.set(k,v),removeItem:k=>data.delete(k)}
}
test('draft survives reload, preserves editable fields, and excludes inline image bytes',()=>{
  const s=storage()
  assert.equal(readDraft(s).model,'')
  const draft={...readDraft(s),model:'ming-design',prompt:'A beautiful lake',count:12,seed:17,ratio:'2:3',
    chosen:{id:'a',url:'https://example.test/a.png',thumb:'data:image/png;base64,abc',kind:'image'}}
  assert.equal(saveDraft(s,draft),true)
  assert.equal(readDraft(s).prompt,draft.prompt)
  assert.equal(readDraft(s).model,'ming-design')
  assert.equal(readDraft(s).ratio,'2:3')
  assert.equal(readDraft(s).count,12)
  assert.equal(readDraft(s).seed,17)
  assert.equal(readDraft(s).chosen.thumb,undefined)
  assert.equal(saveDraft(null,draft),false)
  assert.equal(readDraft(null).prompt,'')
})
test('pending registration is independent from subsequent draft edits and only cleared explicitly',()=>{
  const s=storage(),pending={definition:{version:1,name:'099-ming-test',items:[{prompt:'first'}]},planHash:'hash'}
  assert.equal(savePending(s,pending),true)
  saveDraft(s,{...readDraft(s),prompt:'edited'})
  assert.deepEqual(readPending(s),pending)
  savePending(s,null)
  assert.equal(readPending(s),null)
})
test('missing thumbnail never causes a remote original or video fetch without opt-in',()=>{
  const url='https://example.test/a.png',asset={kind:'image',url,thumb:url}
  assert.equal(galleryPreview(asset),'')
  assert.equal(galleryPreview(asset,true),url)
  assert.equal(galleryPreview({kind:'video',url,thumb:url},true),'')
  const img={src:'preview.webp',getAttribute:()=>img.src}
  handlePreviewError({currentTarget:img},asset)
  assert.equal(img.src,'preview.webp')
  assert.match(img.alt,/预览/)
  handlePreviewError({currentTarget:img},asset,true)
  assert.equal(img.src,url)
})
test('late detail and unversioned or different task responses never replace newer snapshot',()=>{
  const current={name:'a',updated_at:10,status:'completed',jobs:[]}
  assert.equal(mergeSnapshot(current,{name:'a',updated_at:9,status:'running',jobs:[{}]}),current)
  assert.equal(mergeSnapshot(current,{name:'a',status:'running'}),current)
  assert.equal(mergeSnapshot(current,{name:'b',updated_at:11}),current)
  assert.equal(mergeSnapshot(current,null),current)
})
function directory(n=20){
  const rows=Array.from({length:n},(_,i)=>({id:'work-'+i,name:'work-'+i}))
  const assets=ref([]),calls=[]
  let running=0,peak=0,fail=new Set(),listingFails=false
  const state=createWorksState({live_studio:true,remote_works:true},assets,{
    getWorks:async()=>{if(listingFails)throw Error('offline');return {works:rows}},
    getWork:async id=>{
      calls.push(id);running++;peak=Math.max(peak,running)
      await new Promise(r=>setTimeout(r,5))
      running--
      if(fail.has(id))throw Error('unavailable')
      return {id,assets:[{id:id+'/001',project:id,url:'https://example.test/'+id+'.png'}],published:1,expected:1}
    }
  })
  return {state,assets,calls,fail,setListingFailure:()=>{listingFails=true},peak:()=>peak}
}
test('HF initial page and load-more are bounded; duplicate requests share one in-flight read',async()=>{
  const {state,assets,calls,peak}=directory()
  try{
    await state.refresh()
    assert.equal(calls.length,0)
    await Promise.all([state.loadVisible(['work-0','work-1','work-2','work-3','work-4','work-5','work-6','work-7','work-8']),state.load('work-0')])
    assert.equal(calls.length,8)
    assert.equal(new Set(calls).size,8)
    assert.equal(state.loadedCount.value,8)
    assert.equal(assets.value.length,8)
    await state.loadMore()
    assert.equal(calls.length,16)
    assert.equal(state.loadedCount.value,16)
    assert.equal(peak(),4)
    assert.equal(state.hasMore.value,true)
    await state.loadMore()
    assert.equal(state.hasMore.value,false)
    assert.equal(calls.length,20)
  }finally{state.dispose()}
})
test('rapid page change skips old queued page and errors preserve verified media',async()=>{
  const {state,assets,calls,fail,setListingFailure}=directory()
  try{
    await state.refresh()
    const first=state.loadVisible(Array.from({length:8},(_,i)=>'work-'+i))
    await new Promise(r=>setTimeout(r,1))
    await state.loadVisible(['work-10','work-11'])
    await first
    assert.ok(calls.includes('work-10'))
    assert.ok(!calls.includes('work-7'))
    const prior=assets.value.slice()
    fail.add('work-10')
    await state.load('work-10',{force:true})
    assert.match(state.error.value,/work-10/)
    await state.load('work-12')
    assert.match(state.error.value,/work-10/)
    assert.deepEqual(assets.value.filter(a=>a.project==='work-10'),prior.filter(a=>a.project==='work-10'))
    setListingFailure()
    await state.refresh()
    assert.ok(assets.value.length>=prior.length)
    assert.match(state.error.value,/offline/)
  }finally{state.dispose()}
})
test('HTTP timeout, cancellation and malformed success are distinguishable',async()=>{
  const original=globalThis.fetch
  try{
    globalThis.fetch=async (_path,{signal})=>new Promise((_,reject)=>{
      if(signal.aborted)reject(signal.reason)
      else signal.addEventListener('abort',()=>reject(signal.reason),{once:true})
    })
    await assert.rejects(jsonRequest('/api/test',{timeout:5}),{name:'TimeoutError'})
    const controller=new AbortController()
    const pending=jsonRequest('/api/test',{signal:controller.signal})
    controller.abort()
    await assert.rejects(pending,{name:'AbortError'})
    globalThis.fetch=async()=>({ok:true,json:async()=>{throw Error('broken')}})
    await assert.rejects(jsonRequest('/api/test'),/invalid JSON/)
    globalThis.fetch=async()=>({ok:false,status:409,json:async()=>({error:'conflict'})})
    await assert.rejects(jsonRequest('/api/test'),{status:409,message:'conflict'})
  }finally{globalThis.fetch=original}
})

test('video drafts preserve both frame slots and numeric duration without leaking unrelated inputs', async()=>{
  const {draftTask, requiredInputs, validReference, nativeWorkAsset}=await import('../src/atelier-task.js')
  const ref={path:'workflow-inputs/preview-originals/'+'a'.repeat(64),sha256:'a'.repeat(64),size:123}
  const inputs={first_frame:ref,last_frame:{...ref,sha256:'b'.repeat(64)}}
  const model={inputs:{fl2va:{first_frame:20*1048576,last_frame:20*1048576}}}
  assert.deepEqual(requiredInputs(model,'fl2va'),model.inputs.fl2va)
  const task=draftTask({name:'099-pika-test',workflow:'pika-fl2va',ratio:'16:9',quality:'768p',prompt:'a lake',count:2,seed:12,seconds:7,inputs,delivery:'project'})
  assert.deepEqual(task.params,{seconds:7})
  assert.equal(task.items[0].first_frame.artifact.path,ref.path)
  assert.equal(task.items[1].last_frame.artifact.sha256,'b'.repeat(64))
  assert.equal(task.items[1].seed,13)
  assert.equal(task.items[0].image,undefined)
  assert.equal(validReference(ref,20*1048576),true)
  assert.equal(validReference({...ref,size:20*1048576+1},20*1048576),false)
  assert.equal(validReference({...ref,path:'workflow-inputs/managed-v1/'+ref.sha256},64*1048576),false)
  const work='099-archive--'+'a'.repeat(64),asset={id:work+'/image/001',project:work,kind:'image',url:'https://example.test/original.png'}
  assert.equal(nativeWorkAsset(asset),true)
  assert.equal(nativeWorkAsset({...asset,kind:'video'}),false)
  const s=storage()
  saveDraft(s,{...readDraft(s),model:'pika',mode:'fl2va',seconds:7,inputSlot:'last_frame',sources:{
    first_frame:{asset,artifact:ref},last_frame:{asset,artifact:inputs.last_frame}
  }})
  const restored=readDraft(s)
  assert.equal(restored.mode,'fl2va')
  assert.equal(restored.seconds,7)
  assert.equal(restored.inputSlot,'last_frame')
  assert.equal(restored.sources.last_frame.artifact.sha256,'b'.repeat(64))
})
test('old image draft migrates to one input slot',()=>{
  const s=storage()
  s.setItem('studio.draft.v1',JSON.stringify({model:'minimax',mode:'i2i',path:'model-results/a',digest:'a'.repeat(64),size:42,chosen:{id:'a',url:'a.png',kind:'image'}}))
  const draft=readDraft(s)
  assert.deepEqual(draft.sources.image.artifact,{path:'model-results/a',sha256:'a'.repeat(64),size:42})
  assert.equal(draft.sources.image.asset.id,'a')
})
