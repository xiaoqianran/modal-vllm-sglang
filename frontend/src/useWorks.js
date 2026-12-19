import { computed, ref, onUnmounted } from 'vue'
import { getWorks, getWork } from './api.js'

const PAGE_SIZE=8,MAX_REQUESTS=4

// A transient directory view: no global remote catalog or local media cache.
export function createWorksState(initial,assets,requests={getWorks,getWork}){
  const enabled=!!initial.live_studio&&!!initial.remote_works
  const works=ref([]),listingError=ref(''),detailErrors=ref({})
  const listingLoading=ref(false),pendingDetails=ref(0)
  const loading=computed(()=>listingLoading.value||pendingDetails.value>0)
  const error=computed(()=>listingError.value||Object.values(detailErrors.value).join('；'))
  const loadedCount=computed(()=>works.value.filter(w=>w.loaded).length)
  const hasMore=computed(()=>loadedCount.value<works.value.length)
  const active=new Map(),queue=[],controller=new AbortController()
  let listing,more,visiblePump,visibleVersion=0,visibleIds=[],visibleForce=false,running=0,disposed=false

  async function refresh(){
    if(!enabled||disposed)return []
    if(listing)return listing
    listingLoading.value=true
    listing=(async()=>{
      try{
        const result=await requests.getWorks({signal:controller.signal})
        if(!Array.isArray(result.works))throw Error('Invalid HF directory response')
        if(disposed)return []
        const previous=new Map(works.value.map(w=>[w.id,w])),ids=new Set(result.works.map(w=>w.id))
        works.value=result.works.map(w=>({...previous.get(w.id),...w}))
        assets.value=assets.value.filter(a=>ids.has(a.project))
        detailErrors.value=Object.fromEntries(Object.entries(detailErrors.value).filter(([id])=>ids.has(id)))
        listingError.value='';return works.value
      }catch(e){
        if(!disposed)listingError.value='无法读取 HF 作品目录：'+e.message
        return works.value
      }finally{listingLoading.value=false;listing=undefined}
    })()
    return listing
  }
  function isRemote(id){return enabled&&works.value.some(w=>w.id===id)}

  // Global concurrency cap also applies when a user opens an album during prefetch.
  function drain(){
    while(!disposed&&running<MAX_REQUESTS&&queue.length){
      const {run,resolve}=queue.shift()
      running++
      Promise.resolve().then(run).then(resolve,()=>resolve(null)).finally(()=>{running--;drain()})
    }
  }
  function schedule(run){
    return new Promise(resolve=>{queue.push({run,resolve});drain()})
  }

  function load(id,{force=false}={}){
    if(!isRemote(id)||disposed)return Promise.resolve(null)
    if(active.has(id))return active.get(id)
    if(!force&&works.value.find(w=>w.id===id)?.loaded)return Promise.resolve(true)
    pendingDetails.value++
    const pending=schedule(async()=>{
      try{
        if(disposed||!isRemote(id))return null
        const detail=await requests.getWork(id,{signal:controller.signal})
        if(detail.id!==id||!Array.isArray(detail.assets))throw Error('Invalid HF work response')
        if(disposed||!isRemote(id))return null
        assets.value=[...assets.value.filter(a=>a.project!==id),...detail.assets]
        works.value=works.value.map(w=>w.id===id?{...w,loaded:true,published:detail.published,expected:detail.expected,localTaskId:detail.local_task_id||null}:w)
        delete detailErrors.value[id]
        return detail
      }catch(e){
        if(!disposed)detailErrors.value[id]='无法读取 '+(works.value.find(w=>w.id===id)?.name||id)+'：'+e.message
        return null
      }
    }).finally(()=>{active.delete(id);pendingDetails.value--})
    active.set(id,pending)
    return pending
  }

  // At most the visible album page; cancel unscheduled reads after a page change.
  function loadVisible(ids,{force=false}={}){
    visibleIds=[...new Set(ids)].filter(isRemote).slice(0,PAGE_SIZE);visibleForce=force;visibleVersion++
    if(visiblePump||disposed||!enabled)return visiblePump
    visiblePump=Promise.resolve().then(async()=>{
      let version
      do{
        version=visibleVersion
        const page=visibleIds,force=visibleForce
        for(let i=0;i<page.length&&!disposed&&version===visibleVersion;i+=MAX_REQUESTS)
          await Promise.all(page.slice(i,i+MAX_REQUESTS).map(id=>load(id,{force})))
      }while(!disposed&&version!==visibleVersion)
    }).finally(()=>{visiblePump=undefined})
    return visiblePump
  }

  // "All media" grows by bounded pages, not a recursive enumeration of all albums.
  function loadMore(){
    if(!enabled||disposed)return Promise.resolve()
    if(more)return more
    more=(async()=>{
      const list=works.value.length?works.value:await refresh()
      const pending=list.filter(w=>!w.loaded)
      const next=[...pending.filter(w=>!detailErrors.value[w.id]),...pending.filter(w=>detailErrors.value[w.id])].slice(0,PAGE_SIZE)
      for(let i=0;i<next.length&&!disposed;i+=MAX_REQUESTS)
        await Promise.all(next.slice(i,i+MAX_REQUESTS).map(w=>load(w.id)))
    })().finally(()=>{more=undefined})
    return more
  }

  function dispose(){
    disposed=true;controller.abort()
    for(const entry of queue.splice(0))entry.resolve(null)
  }
  return {enabled,works,error,loading,refresh,load,loadVisible,loadMore,loadedCount,hasMore,isRemote,dispose}
}
export function useWorks(initial,assets){
  const state=createWorksState(initial,assets)
  onUnmounted(state.dispose)
  return state
}
