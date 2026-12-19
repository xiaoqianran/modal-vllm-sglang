const DRAFT_KEY='studio.draft.v1',PENDING_KEY='studio.pendingRegistration.v1'
const defaults={model:'',mode:'t2i',prompt:'',ratio:'1:1',quality:'2k',name:'099-atelier',count:1,
  path:'',digest:'',size:'',seed:42,delivery:'project',chosen:null,sources:{},inputSlot:'image',seconds:5}
function read(storage,key){try{return JSON.parse(storage.getItem(key))}catch{return null}}
function write(storage,key,value){
  try{if(value==null)storage.removeItem(key);else storage.setItem(key,JSON.stringify(value));return true}
  catch{return false}
}
export function referenceDraft(asset){
  if(!asset||typeof asset.id!=='string'||typeof asset.url!=='string')return null
  return Object.fromEntries(['id','project','name','title','url','thumb','preview','kind']
    .filter(k=>typeof asset[k]==='string'&&!asset[k].startsWith('data:')).map(k=>[k,asset[k]]))
}
export function readDraft(storage){
  const value=read(storage,DRAFT_KEY),result=freshDraft()
  if(!value||typeof value!=='object'||Array.isArray(value))return result
  for(const key of Object.keys(defaults)){
    if(key==='chosen'||key==='sources')continue
    if(key==='size'&&(typeof value[key]==='number'||typeof value[key]==='string'))result[key]=value[key]
    else if(typeof value[key]===typeof defaults[key])result[key]=value[key]
  }
  result.chosen=referenceDraft(value.chosen)
  result.sources=cleanSources(value.sources)
  // Read pre-video drafts without dropping their original edit references.
  if(!result.sources.image&&(result.path||result.chosen)){
    result.sources.image={asset:result.chosen,artifact:{path:result.path,sha256:result.digest,size:result.size}}
  }
  if(!['t2i','i2i','t2va','fl2va'].includes(result.mode))result.mode='t2i'
  if(!['project','huggingface','local'].includes(result.delivery))result.delivery='project'
  return result
}
function cleanSources(sources){
  const result={}
  for(const field of ['image','first_frame','last_frame']){
    const source=sources?.[field]
    if(!source||typeof source!=='object')continue
    const ref=source.artifact||{}
    result[field]={asset:referenceDraft(source.asset),artifact:{
      path:typeof ref.path==='string'?ref.path:'',
      sha256:typeof ref.sha256==='string'?ref.sha256:'',
      size:typeof ref.size==='string'||typeof ref.size==='number'?ref.size:''
    }}
  }
  return result
}
export function saveDraft(storage,draft){return write(storage,DRAFT_KEY,{...draft,chosen:referenceDraft(draft.chosen),sources:cleanSources(draft.sources)})}
export function readPending(storage){
  const p=read(storage,PENDING_KEY)
  return p?.definition?.version===1&&typeof p.definition.name==='string'&&typeof p.planHash==='string'?p:null
}
export function savePending(storage,pending){return write(storage,PENDING_KEY,pending)}
export function freshDraft(){return {...defaults,sources:{}}}
