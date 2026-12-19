<script setup>
import { computed, ref, watch, onMounted, onUnmounted } from 'vue'
import PromptCopyButton from './PromptCopyButton.vue'
import { galleryPreview, handlePreviewError } from './catalog.js'
import { readDraft, saveDraft, readPending, savePending, freshDraft } from './useDraft.js'
import { validateTask, submitTask, getTask, resumeTask, getModels, prepareWorkInput } from './api.js'
import { availableModels, modelCanvases, canvasOptions, selectCanvas, validSeed, draftTask, modeLabels, inputLabels, requiredInputs, validReference, nativeWorkAsset } from './atelier-task.js'
import { Aperture, ImagePlus, Download, Film, X, Search, Sparkles, Maximize2, ChevronRight } from 'lucide-vue-next'
const props=defineProps({assets:{type:Array,default:()=>[]},source:Object,live:Boolean,catalog:Array})
const emit=defineEmits(['browse','preview','source-consumed'])
const storage=(()=>{try{return window.localStorage}catch{return null}})()
const saved=readDraft(storage)
const model=ref(saved.model||(props.catalog??availableModels())[0]?.id||''),mode=ref(saved.mode),prompt=ref(saved.prompt),ratio=ref(saved.ratio),quality=ref(saved.quality),name=ref(saved.name),count=ref(saved.count),search=ref(''),notice=ref('')
const sources=ref(saved.sources),inputSlot=ref(saved.inputSlot),seconds=ref(saved.seconds),preparing=ref(false)
const seed=ref(saved.seed),submitting=ref(false),taskId=ref(''),safeToClose=ref(false),taskStatus=ref('')
const pending=ref(readPending(storage)),draftSaved=ref(!!storage)
let pollVersion=0,pollController
const lastTaskKey = 'studio.lastTask'
const backendModels=ref(props.catalog??null),connected=ref(false),capabilityError=ref(''),delivery=ref(saved.delivery)
const models=computed(()=>backendModels.value??availableModels())
const activeModel=computed(()=>models.value.find(m=>m.id===model.value))
const workflow=computed(()=>activeModel.value?.workflows[mode.value]||'')
const useSeed=computed(()=>activeModel.value?.seeds?.[mode.value]??model.value.startsWith('minimax'))
const inputLimits=computed(()=>requiredInputs(activeModel.value,mode.value))
const inputFields=computed(()=>Object.keys(inputLimits.value))
const durationRule=computed(()=>activeModel.value?.controls?.[mode.value]?.seconds)
const modes=computed(()=>Object.keys(activeModel.value?.workflows||{}))
const chosen=computed(()=>sources.value[inputSlot.value]?.asset||null)
const emptyReference=()=>({path:'',sha256:'',size:''})
function sourceFor(field){return sources.value[field]||{asset:null,artifact:emptyReference()}}
function setReference(field,key,value){
  const source=sourceFor(field)
  sources.value={...sources.value,[field]:{...source,artifact:{...source.artifact,[key]:value}}}
}
function clearSource(){
  const next={...sources.value};delete next[inputSlot.value];sources.value=next
}
function ensureMode(){
  if(!activeModel.value)model.value=models.value[0]?.id||''
  if(!activeModel.value?.workflows[mode.value]){
    const available=Object.keys(activeModel.value?.workflows||{})
    mode.value=available.find(m=>!Object.keys(requiredInputs(activeModel.value,m)).length)||available[0]||'t2i'
  }
  if(!inputFields.value.includes(inputSlot.value))inputSlot.value=inputFields.value[0]||''
}
watch([model,models,mode],ensureMode,{immediate:true})
watch(durationRule,r=>{if(r&&(!Number.isInteger(seconds.value)||seconds.value<r.minimum||seconds.value>r.maximum))seconds.value=r.default},{immediate:true})
const canSend=computed(()=>props.live&&connected.value)
const statusLabels = {
  local_registered: '本地已登记',
  submitting: '云端提交中',
  submission_uncertain: '提交结果不确定',
  cloud_owned: '云端已接管',
  delivering: '正在交付',
  completed: '已完成',
  failed: '任务失败',
}
let pollTimer
let polling = false
let mounted = true
const images=computed(()=>props.assets.filter(a=>a.kind==='image'))
const library=computed(()=>images.value.filter(a=>[a.title,a.name,a.project].join(' ').toLowerCase().includes(search.value.toLowerCase())).slice(0,30))
const canvases=computed(()=>modelCanvases(activeModel.value,mode.value))
const ratios=computed(()=>canvasOptions(canvases.value))
const qualities=computed(()=>Object.keys(canvases.value))
const dims=computed(()=>canvases.value[quality.value]?.[ratio.value]||[])
const validSize=computed(()=>dims.value.length===2)
watch(canvases,c=>{const next=selectCanvas(c,ratio.value,quality.value);ratio.value=next.ratio;quality.value=next.quality},{immediate:true})
function chooseRatio(r){const next=selectCanvas(canvases.value,r,quality.value);ratio.value=next.ratio;quality.value=next.quality}
const validDuration=computed(()=>!durationRule.value||Number.isInteger(seconds.value)&&seconds.value>=durationRule.value.minimum&&seconds.value<=durationRule.value.maximum)
const ready=computed(()=>prompt.value.trim()&&/^\d{3}(?:-[a-z0-9]+)+$/.test(name.value)&&name.value.length<=64&&!!workflow.value&&validSize.value&&validDuration.value&&(!useSeed.value||validSeed(seed.value))&&inputFields.value.every(f=>validReference(sourceFor(f).artifact,inputLimits.value[f]))&&Number.isInteger(count.value)&&count.value>=1&&count.value<=12&&!preparing.value)
function choose(a){
  if(a?.kind!=='image')return
  // Preserve the selected operation (especially first/last frame slots).
  if(!inputFields.value.length){
    const editor=activeModel.value?.workflows.i2i?activeModel.value:activeModel.value?.workflows.fl2va?activeModel.value:models.value.find(m=>m.workflows.i2i)
    if(!editor)return
    model.value=editor.id;mode.value=editor.workflows.i2i?'i2i':'fl2va'
  }
  const fields=Object.keys(requiredInputs(activeModel.value,mode.value))
  const field=fields.includes(inputSlot.value)?inputSlot.value:fields[0]
  if(!field)return
  inputSlot.value=field
  const old=sourceFor(field)
  const ref=old.asset?.id===a.id&&validReference(old.artifact,inputLimits.value[field])?old.artifact:
    nativeWorkAsset(a)?emptyReference():a.artifact?{...a.artifact}:emptyReference()
  sources.value={...sources.value,[field]:{asset:a,artifact:ref}}
  notice.value=nativeWorkAsset(a)&&!validReference(ref,inputLimits.value[field])?'已选择馆藏原图，点击准备原件后即可使用。':''
}
watch(()=>props.source,a=>{if(a){choose(a);emit('source-consumed')}},{immediate:true})
async function prepareSource(field){
  const source=sourceFor(field),asset=source.asset,limit=inputLimits.value[field]
  if(!canSend.value||preparing.value||!nativeWorkAsset(asset))return
  preparing.value=true
  try{
    const result=await prepareWorkInput(asset.project,asset.id,field)
    if(!validReference(result.artifact,limit))throw Error('无效的原件回执')
    if(sourceFor(field).asset?.id===asset.id&&sourceFor(field).asset?.url===asset.url){
      sources.value={...sources.value,[field]:{asset:sourceFor(field).asset,artifact:result.artifact}}
      notice.value=result.source==='modal'?'已验证并复用云端原件。':'已验证 HF 归档原件并准备任务引用。'
    }
  }catch(e){notice.value='准备原件失败：'+e.message}
  finally{preparing.value=false}
}
const draftFields={model,mode,prompt,ratio,quality,name,count,seed,delivery,sources,inputSlot,seconds}
watch(Object.values(draftFields),()=>{
  draftSaved.value=saveDraft(storage,Object.fromEntries(Object.entries(draftFields).map(([k,v])=>[k,v.value])))
},{flush:'post'})
function newDraft(){
  if(submitting.value||pending.value||preparing.value)return
  if(prompt.value.trim()&&!window.confirm('清空当前草稿？已登记任务不会删除。'))return
  const next=freshDraft()
  next.model=models.value[0]?.id||''
  next.name='099-atelier-'+new Date().toISOString().replace(/[^0-9]/g,'').slice(0,14)
  for(const [k,v] of Object.entries(draftFields))v.value=next[k]
  notice.value='已新建草稿。'
}
const task=computed(()=>draftTask({name:name.value,workflow:workflow.value,ratio:ratio.value,quality:quality.value,prompt:prompt.value,count:count.value,seed:useSeed.value?seed.value:undefined,delivery:delivery.value,seconds:durationRule.value?seconds.value:undefined,inputs:Object.fromEntries(inputFields.value.map(f=>[f,sourceFor(f).artifact]))}))
async function connect(){
 if(!props.live)return
 connected.value=false;capabilityError.value=''
 try{
  const data=await getModels()
  if(!mounted)return
  if(!Array.isArray(data.image_workflows))throw Error('Studio 版本过旧或工作流目录无效，请重启最新版本')
  backendModels.value=data.image_workflows;connected.value=true
 }catch(e){if(mounted)capabilityError.value='本地 Studio 能力读取失败：'+e.message}
}
function save(){if(!ready.value)return;const url=URL.createObjectURL(new Blob([JSON.stringify(task.value,null,2)+'\n'],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name.value+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);notice.value='任务草稿已导出。尚未提交云端。'}
async function validate(){if(!ready.value||!canSend.value||submitting.value)return;submitting.value=true;try{const result=await validateTask(task.value);notice.value='本地校验通过：'+result.jobs+' 个任务 · 交付：'+(result.delivery?.provider||'local')+' · 不会启动 GPU。'}catch(e){notice.value='校验失败：'+e.message}finally{submitting.value=false}}
const recoveryRequired = ref(false)
function showStatus(result) {
  recoveryRequired.value = result.recovery_required
  taskStatus.value = result.status
  safeToClose.value = result.safe_to_close
  if (result.recovery_required) notice.value = result.worker_error || '原云端控制器已停止，可以恢复云端执行。'
  else if (result.archive_errors) notice.value = (result.studio_safe_to_close ? '可以关闭 Studio。' : '请保持 Studio 运行。') + (result.archive_blocked ? 'HF 归档已受阻，请检查权限或完整性错误。' : 'HF 交付出现错误，请查看归档记录。')
  else if (result.worker_error) notice.value = '本地调度需要检查：' + result.worker_error
  else if (result.status === 'submission_uncertain') notice.value = '正在核对原有云端调用。请保持 Studio 运行。'
  else if (result.status === 'failed') notice.value = '任务存在失败项，请在监控中查看结果。'
  else if (result.status === 'completed') notice.value = '创作与交付已完成。'
  else if (result.studio_safe_to_close) notice.value = '剩余工作可在云端继续，可以关闭本地 Studio。'
  else if (result.safe_to_close) notice.value = '本任务可在云端继续，Studio 仍有其他任务需要本地调度。'
  else notice.value = '仍有工作需要本地 Studio，请保持运行。'
}

function invalidatePoll(){
  pollVersion++;clearTimeout(pollTimer);pollController?.abort()
}
function updatePending(value){
  pending.value=value
  if(!savePending(storage,value)){draftSaved.value=false;return false}
  return true
}
async function submit(retry=false){
  if(!canSend.value||submitting.value||(retry?!pending.value:(!ready.value||pending.value)))return
  submitting.value=true;invalidatePoll()
  const definition=retry?pending.value.definition:task.value
  const previousId=taskId.value
  let registering=false
  try{
    const checked=await validateTask(definition)
    if(typeof checked.plan_hash!=='string'||!checked.plan_hash)throw Error('Studio 校验回执缺少计划身份，请更新本地服务')
    if(!retry){
      if(!updatePending({definition,planHash:checked.plan_hash})){
        pending.value=null;throw Error('无法保存登记意图，请恢复浏览器本地存储')
      }
    }else if(checked.plan_hash!==pending.value.planHash){
      throw Error('当前模型或任务配置已变化，请核对原任务，不自动重复提交')
    }
    notice.value='本地校验通过，正在登记 '+checked.jobs+' 个任务…'
    rememberTask(definition.name)
    taskStatus.value='submitting';safeToClose.value=false;registering=true
    const result=await submitTask(definition)
    if(result?.task_id!==definition.name)throw Error('登记回执身份不匹配')
    rememberTask(result.task_id);updatePending(null);showStatus(result)
  }catch(error){
    if(registering){
      if(error.status===409||error.status===403){
        updatePending(null);rememberTask(previousId);taskStatus.value='';safeToClose.value=false
      }else{
        rememberTask(definition.name);safeToClose.value=false;taskStatus.value='submission_uncertain'
      }
    }
    notice.value=registering?'未收到登记确认：'+error.message:'本地校验失败：'+error.message
  }finally{
    submitting.value=false
    if(taskId.value)pollStatus()
  }
}
function rememberTask(id){
  taskId.value=id
  try{localStorage.setItem(lastTaskKey,id)}catch{}
}
async function pollStatus(){
  const id=taskId.value,version=pollVersion
  if(!props.live||!id||polling||!mounted||submitting.value)return
  clearTimeout(pollTimer);polling=true;pollController=new AbortController()
  let again=true
  try{
    const result=await getTask(id,{signal:pollController.signal})
    if(id!==taskId.value||version!==pollVersion||!mounted)return
    if(pending.value?.definition.name===id){
      if(result.plan_hash!==pending.value.planHash){
        taskStatus.value='submission_uncertain';safeToClose.value=false
        notice.value='同名任务的计划身份未确认，请勿提交不同任务。核对后可重试原登记。'
        again=false;return
      }
      updatePending(null)
    }
    showStatus(result);again=!['completed','failed'].includes(result.status)
  }catch(error){
    if(id===taskId.value&&version===pollVersion&&mounted){
      safeToClose.value=false;again=error.status!==404
      notice.value=again?'状态查询暂时失败：'+error.message:'暂无登记记录。可使用原始任务 JSON 重试登记。'
    }
  }finally{
    polling=false;pollController=undefined
    if(mounted&&!submitting.value&&(again||id!==taskId.value||version!==pollVersion))pollTimer=setTimeout(pollStatus,2000)
  }
}
function discardPending(){
  if(submitting.value||!pending.value||!window.confirm('仅清除本地未确认登记追踪，不取消或删除云端任务。确认已经核对后继续？'))return
  updatePending(null);invalidatePoll();rememberTask('');taskStatus.value='';safeToClose.value=false
  notice.value='本地登记追踪已清除；请在任务监控核对原任务。'
}
async function resume(){
  if(!canSend.value||!taskId.value||submitting.value||pending.value)return
  submitting.value=true;invalidatePoll()
  try{showStatus(await resumeTask(taskId.value,recoveryRequired.value))}
  catch(error){notice.value='恢复失败：'+error.message}
  finally{submitting.value=false;pollStatus()}
}
function imageError(e,a){handlePreviewError(e,a)}
onMounted(() => {
  if(!props.live)return
  connect()
  try { taskId.value = pending.value?.definition.name || localStorage.getItem(lastTaskKey) || '' } catch {}
  if(pending.value)taskStatus.value='submission_uncertain'
  pollStatus()
})
onUnmounted(() => { mounted = false; invalidatePoll() })
</script>
<template>
<main class="atelier">
 <header class="atelier-heading"><div><p>Digital Film Archive / 创作</p><h1>Atelier<span>光影工作室</span></h1></div><button class="atelier-quiet" @click="emit('browse')"><Film :size="17"/> 返回作品库 <ChevronRight :size="15"/></button></header>
 <div class="atelier-layout">
  <section class="atelier-workspace" aria-label="创作画布">
   <div class="atelier-stage-bar"><span><Aperture :size="17"/> {{chosen?'参考画面':'新画布'}}</span><span>{{dims.join(' × ')}} <button v-if="chosen" class="atelier-quiet" aria-label="移除参考图" @click="clearSource""><X :size="16"/></button></span></div>
   <div class="atelier-stage"><button v-if="chosen" class="atelier-frame" @click="emit('preview',chosen)"><img v-if="galleryPreview(chosen)" :src="galleryPreview(chosen)" :alt="chosen.title||chosen.name" @error="imageError($event,chosen)"><span v-else>预览不可用，点击查看原图</span><span><Maximize2 :size="15"/> 查看作品</span></button><div v-else class="atelier-empty"><Aperture :size="52" :stroke-width="1"/><h2>从一束光开始。</h2><p>写下你的构想，或从作品库选择一张画面。</p><button class="atelier-quiet" @click="mode=modes[0]"><Sparkles :size="16"/> 新建画面</button></div></div>
   <div class="atelier-stage-caption"><span>{{chosen?.title||chosen?.name||'未命名画面'}}</span><small>{{chosen?.project||'等待创作指令'}}</small></div>
   <div class="atelier-library-head"><h2>参考片库 <small>{{images.length}} 张</small></h2><label><Search :size="15"/><input v-model="search" placeholder="查找参考图" aria-label="查找参考图"></label></div>
   <div class="atelier-contact"><button v-for="a in library" :key="a.id" :class="{selected:chosen?.id===a.id}" :aria-pressed="chosen?.id===a.id" @click="choose(a)"><img v-if="galleryPreview(a)" :src="galleryPreview(a)" :alt="a.title||a.name" loading="lazy" @error="imageError($event,a)"><span v-else>无预览</span><small>{{a.title||a.name}}</small></button><p v-if="!library.length">暂无可显示的作品。打开本地馆藏以载入已有图片。</p></div>
  </section>
  <aside class="atelier-inspector" aria-label="创作设置">
   <h2>创作指令</h2><button class="atelier-quiet" :disabled="submitting||!!pending||preparing" @click="newDraft">新建草稿</button><div class="atelier-modes"><button v-for="operation in modes" :key="operation" :aria-pressed="mode===operation" @click="mode=operation">{{modeLabels[operation]||operation}}</button></div>
   <label>模型<select v-model="model"><option v-for="m in models" :key="m.id" :value="m.id">{{m.label}}</option></select></label>
   <div class="atelier-prompt-field"><div class="atelier-prompt-heading"><label for="atelier-prompt">提示词</label><PromptCopyButton :text="prompt"/></div><textarea id="atelier-prompt" v-model="prompt" rows="6" :placeholder="activeModel?.kind==='video'?'描述镜头运动、动作、音效与故事…':mode==='i2i'?'描述希望修改的内容，保留原图的哪些特征…':'描述构图、光线、色彩与故事…'"></textarea></div>
   <section v-if="inputFields.length" class="atelier-original" aria-label="输入原件">
     <p>先选择输入槽，再从参考片库选图。预览图不会作为推理输入。</p>
     <div class="atelier-modes"><button v-for="field in inputFields" :key="field" :aria-pressed="inputSlot===field" @click="inputSlot=field">{{inputLabels[field]||field}} · {{validReference(sourceFor(field).artifact,inputLimits[field])?'已准备':'待准备'}}</button></div>
     <div v-for="field in inputFields" :key="field" v-show="inputSlot===field" class="atelier-input-slot">
       <p>{{sourceFor(field).asset?.title||sourceFor(field).asset?.name||'未选择参考原件'}} · 最大 {{inputLimits[field]/1048576}} MiB</p>
       <button v-if="nativeWorkAsset(sourceFor(field).asset)" class="atelier-validate" :disabled="!canSend||preparing||submitting" @click="prepareSource(field)">{{preparing?'正在验证原件…':'准备 HF 原件'}}</button>
       <details :open="!validReference(sourceFor(field).artifact,inputLimits[field])&&!nativeWorkAsset(sourceFor(field).asset)"><summary>高级：Volume 原件引用</summary>
         <label>Volume 路径<input :value="sourceFor(field).artifact.path" @input="setReference(field,'path',$event.target.value.trim())" placeholder="model-results/…"></label>
         <label>SHA-256<input :value="sourceFor(field).artifact.sha256" @input="setReference(field,'sha256',$event.target.value.trim())" placeholder="64 位十六进制"></label>
         <label>字节数<input :value="sourceFor(field).artifact.size" @input="setReference(field,'size',$event.target.value)" type="number" min="1" :max="inputLimits[field]"></label>
       </details>
     </div>
   </section>
   <label v-if="durationRule">视频时长（秒）<input v-model.number="seconds" type="number" :min="durationRule.minimum" :max="durationRule.maximum" step="1"></label>
   <label v-if="useSeed">起始随机种子（批次逐张递增）<input v-model.number="seed" type="number" min="0" max="4294967295"></label>
   <fieldset><legend>画幅</legend><div class="atelier-ratios"><button v-for="r in ratios" :key="r" :aria-pressed="ratio===r" @click="chooseRatio(r)">{{r}}</button></div></fieldset>
   <fieldset><legend>分辨率 <small>{{dims.join(' × ')}}</small></legend><div class="atelier-modes"><button v-for="q in qualities" :key="q" :aria-pressed="quality===q" :disabled="!canvases[q]?.[ratio]" @click="quality=q">{{q.toUpperCase()}}</button></div><p v-if="!validSize" class="atelier-warning">当前工作流没有可用的画幅或分辨率。</p></fieldset>
   <div class="atelier-fields"><label>任务名称<input v-model.trim="name" placeholder="099-atelier"></label><label>数量<input v-model.number="count" type="number" min="1" max="12"></label></div>
   <label>交付方式<select v-model="delivery"><option value="project">项目配置（默认）</option><option value="huggingface">HF 默认归档桶</option><option value="local">仅本地</option></select></label>
   <p v-if="!live" class="atelier-note">离线馆藏 · 仅可导出任务 JSON。运行 python run.py studio 后可提交。</p><p v-else-if="!connected" class="atelier-note" role="status">{{capabilityError||'正在读取模型能力…'}} <button v-if="capabilityError" class="atelier-quiet" @click="connect">重试</button></p>
   <div class="atelier-actions"><button class="atelier-validate" :disabled="!ready||!canSend||submitting" @click="validate">本地校验</button><button class="atelier-submit" :disabled="!ready||!canSend||submitting||!!pending" @click="submit(false)"><Sparkles :size="18"/> {{submitting?'正在处理…':'提交正式任务'}}</button><button class="atelier-quiet" :disabled="!ready" @click="save"><Download :size="16"/> 导出 JSON</button></div>
   <p v-if="taskId" class="atelier-task-state"><strong>{{taskId}}</strong><span :class="{owned:safeToClose}">{{statusLabels[taskStatus] || '正在读取状态'}}</span></p>
   <button v-if="live && pending" class="atelier-validate" :disabled="!canSend||submitting" @click="submit(true)">重试原登记（不改变原任务）</button>
   <button v-if="live && pending" class="atelier-quiet" :disabled="submitting" @click="discardPending">清除本地登记追踪</button>
   <button v-if="live && !pending && taskId && taskStatus && !['completed', 'failed'].includes(taskStatus)" class="atelier-validate" :disabled="!canSend||submitting" @click="resume">{{ recoveryRequired ? '恢复云端执行' : '同步任务' }}</button>
   <p class="atelier-note">{{draftSaved?'草稿仅保存在当前浏览器。':'本地草稿保存失败，请导出 JSON 备份。'}}</p>
   <p class="atelier-note" role="status">{{notice||'本地设计预览。导出正式 Task JSON，不会启动 GPU 或产生费用。'}}</p>
   <details class="atelier-json"><summary>查看任务 JSON</summary><pre>{{JSON.stringify(task,null,2)}}</pre></details>
  </aside>
 </div>
</main>
</template>
<style scoped>
.atelier-prompt-field{min-width:0;padding:10px 12px;border:1px solid var(--line);border-inline-start:3px solid var(--accent);border-radius:6px;background:var(--soft);background:color-mix(in srgb,var(--accent) 9%,var(--surface))}
.atelier-prompt-heading{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:7px}
.atelier-prompt-heading label{margin:0;color:var(--accent)}
.atelier-prompt-field textarea{display:block;width:100%;box-sizing:border-box;resize:vertical}
</style>
