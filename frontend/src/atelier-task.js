// Legacy offline fallback. The live catalog is derived from actual Task contracts.
export const imageModels = [
  { id:'minimax', label:'MiniMax H3 Image · SGLang', workflows:{t2i:'minimax-t2i',i2i:'minimax-i2i'} },
  { id:'minimax-omni', label:'MiniMax H3 Image · vLLM Omni', workflows:{t2i:'minimax-omni-t2i',i2i:'minimax-omni-i2i'} },
  { id:'moss', label:'MOSS Image', workflows:{t2i:'moss-t2i'} },
]
export function availableModels(capabilities=null) {
  if(capabilities===null)return imageModels
  return imageModels.flatMap(m=>{
    const workflows=Object.fromEntries(Object.entries(m.workflows).filter(([mode])=>capabilities[m.id+'.'+mode]?.output==='image'))
    return Object.keys(workflows).length?[{...m,workflows}]:[]
  })
}
export function canvasDimensions(ratio,quality){
  const edge={'1k':1024,'2k':2048,'4k':4096}[quality],[w,h]=ratio.split(':').map(Number)
  return [Math.floor(edge*w/Math.max(w,h)),Math.floor(edge*h/Math.max(w,h))]
}
export function validCanvas(model,dims){
  return dims.every(v=>Number.isInteger(v)&&v>0)&&(!model.startsWith('minimax')||(dims.every(v=>v%32===0)&&dims[0]*dims[1]>=1048576&&dims[0]*dims[1]<=20971520))
}
export const validSeed=seed=>Number.isInteger(seed)&&seed>=0&&seed<2**32
export const modeLabels={t2i:'文生图',i2i:'图生图',t2va:'文生视频',fl2va:'首尾帧生视频'}
export const inputLabels={image:'编辑原图',first_frame:'首帧',last_frame:'尾帧'}
export function requiredInputs(model,mode){
  return model?.inputs?.[mode] ?? (mode==='i2i'?{image:64*1024*1024}:{})
}
export function validReference(ref,limit){
  return !!ref&&typeof ref.path==='string'&&/^(model-results|workflow-inputs)\/[A-Za-z0-9_./-]+$/.test(ref.path)
    &&!ref.path.split('/').some(p=>!p||p==='.'||p==='..')
    &&!ref.path.startsWith('workflow-inputs/managed-v1/')
    &&typeof ref.sha256==='string'&&/^[a-f0-9]{64}$/.test(ref.sha256)
    &&Number.isSafeInteger(Number(ref.size))&&Number(ref.size)>0&&Number(ref.size)<=limit
}
export function nativeWorkAsset(asset){
  return asset?.kind==='image'&&typeof asset.project==='string'
    &&/^(?:[A-Za-z0-9][A-Za-z0-9_-]{0,63}--[a-f0-9]{64}|20\d{6}\.[A-Za-z0-9][A-Za-z0-9_-]{0,63}--[a-f0-9]{16})$/.test(asset.project)
    &&typeof asset.id==='string'&&asset.id.startsWith(asset.project+'/')
    &&asset.id.split('/').length===3
}
export function draftTask({name,workflow,ratio,quality,prompt,count,seed,image,inputs,seconds,delivery}){
  return {version:1,name,workflow,render:{aspect_ratio:ratio,resolution:quality},
    ...(delivery==='project'?{}:{delivery:{provider:delivery}}),
    ...(seconds===undefined?{}:{params:{seconds}}),
    items:Array.from({length:Math.max(0,Math.min(12,Number(count)||0))},(_,i)=>({
      id:String(i+1).padStart(3,'0'),prompt:prompt.trim(),
      ...(seed===undefined?{}:{seed:(seed+i)%2**32}),
      ...(image?{image:{artifact:image}}:{}),
      ...Object.fromEntries(Object.entries(inputs||{}).map(([field,ref])=>[field,{artifact:{
        path:ref?.path||'',sha256:ref?.sha256||'',size:Number(ref?.size)||0}}]))
    }))}
}

export const offlineRatios = ['16:9','4:3','1:1','3:4','9:16']
export const offlineQualities = ['1k','2k','4k']

// In live mode the model validator, not a browser formula, decides acceptance.
export function modelCanvases(model, mode) {
  if (!model?.workflows[mode]) return {}
  if (model.canvases) return model.canvases[mode] || {}
  return Object.fromEntries(offlineQualities.map(q => [q, Object.fromEntries(
    offlineRatios.map(r => [r, canvasDimensions(r,q)]).filter(([,d]) => validCanvas(model.id,d))
  )]))
}
export function canvasOptions(canvases) {
  return [...new Set(Object.values(canvases).flatMap(c => Object.keys(c)))]
}
export function selectCanvas(canvases, ratio, quality) {
  if (canvases[quality]?.[ratio]) return {ratio,quality}
  const tiers=Object.keys(canvases)
  const chosen=tiers.find(q=>canvases[q][ratio]&&q==='2k')||tiers.find(q=>canvases[q][ratio])
  if(chosen)return {ratio,quality:chosen}
  const q=canvases[quality]?quality:tiers[0]
  return {ratio:Object.keys(canvases[q]||{})[0]||ratio,quality:q||quality}
}
