<script setup>
import { computed, ref, watch, nextTick, onUnmounted } from 'vue'
import { gsap } from 'gsap'
import { galleryPreview, handlePreviewError } from './catalog.js'
import { ArrowUpRight, ArrowDown, ChevronLeft, ChevronRight, Play, Search, X } from 'lucide-vue-next'
const props=defineProps({loading:Boolean,error:String,assets:Array,works:{type:Array,default:()=>[]},groupLabel:Function})
const emit=defineEmits(['create','album','browse','preview','cover','visible'])
const search=ref(''),page=ref(1),pageSize=8,chosen=ref('')
const names={'024-moss-before-summer-ends-12':['Before Summer Ends','夏日终章'],'025-moss-natural-dreamcore-12':['The Shape of Dreams','自然梦核'],'027-moss-impossible-nature-12':['Impossible Nature','不可能的自然'],'026-moss-surreal-cinema-12':['Beyond the Real','超现实电影'],'022-minimax-cinematic-atlas-12':['Cinematic Atlas','电影图鉴'],'015-isolated':['Before the Rain Stops','雨停之前']}
const albums=computed(()=>{
 const m=new Map(props.works.map(w=>[w.id,[]]))
 for(const a of props.assets){if(!m.has(a.project))m.set(a.project,[]);m.get(a.project).push(a)}
 const summaries=new Map(props.works.map(w=>[w.id,w]))
 return [...m].sort((a,b)=>b[0].localeCompare(a[0])).map(([id,items])=>{
  items.sort((a,b)=>a.name.localeCompare(b.name))
  const w=summaries.get(id),name=w?.name||id,cover=items.find(a=>a.kind==='image'&&galleryPreview(a))||items.find(a=>galleryPreview(a))||items[0]
  return {id,items,cover,title:names[name]?.[0]||props.groupLabel(id),subtitle:names[name]?.[1]||name.split('-')[0],
          count:w&&w.published==null?null:items.length,video:items.filter(a=>a.kind==='video').length}
 })
})
const featured=computed(()=>albums.value.filter(a=>galleryPreview(a.cover)).slice(0,5))
const hero=computed(()=>featured.value.find(a=>a.id===chosen.value)||featured.value[0])
let animation
watch(()=>galleryPreview(hero.value?.cover),async(src)=>{emit('cover',src||'');await nextTick();animation?.kill();if(!src||window.matchMedia('(prefers-reduced-motion: reduce)').matches)return;const pic=document.querySelector('.archive-hero-picture img'),title=document.querySelector('.archive-hero-content h1');if(pic&&title){animation=gsap.timeline().fromTo(pic,{scale:1.065,opacity:.35},{scale:1,opacity:1,duration:.95,ease:'power3.out'}).fromTo(title,{y:22,opacity:0},{y:0,opacity:1,duration:.52,ease:'power3.out'},.12)}},{immediate:true})
onUnmounted(()=>animation?.kill())
const visible=computed(()=>albums.value.filter(a=>[a.title,a.subtitle,a.id].join(' ').toLowerCase().includes(search.value.trim().toLowerCase())))
const pages=computed(()=>Math.max(1,Math.ceil(visible.value.length/pageSize)))
watch(pages,n=>{page.value=Math.min(page.value,n)})
const rows=computed(()=>visible.value.slice((Math.min(page.value,pages.value)-1)*pageSize,Math.min(page.value,pages.value)*pageSize))
watch(()=>rows.value.map(a=>a.id).join('|'),()=>emit('visible',rows.value.map(a=>a.id)),{immediate:true})
function move(d){if(!featured.value.length)return;const i=featured.value.findIndex(a=>a.id===hero.value?.id);chosen.value=featured.value[(i+d+featured.value.length)%featured.value.length].id}
function go(n){page.value=Math.max(1,Math.min(pages.value,n));document.querySelector('#archive-index')?.scrollIntoView({block:'start'})}
function coverError(event,asset){handlePreviewError(event,asset)}
</script>
<template>
<main class="archive-home">
<section v-if="hero" class="archive-hero">
 <div class="archive-hero-picture" :key="hero.id"><img :src="galleryPreview(hero.cover)" @error="coverError($event,hero.cover)" :alt="hero.title" fetchpriority="high"></div>
 <div class="archive-hero-shade"></div>
 <div class="archive-hero-content"><div class="archive-hero-meta"><span>精选馆藏</span><span>Film {{hero.id.split('-')[0]}}</span></div><h1>{{hero.title}}</h1><p>{{hero.subtitle}} <span class="archive-dot"/> {{hero.count??'待读取'}} 个画面</p><button class="archive-enter" @click="emit('album',hero.id,$event.currentTarget.closest('.archive-hero').querySelector('.archive-hero-picture'))">进入专辑 <ArrowUpRight :size="19"/></button></div>
 <div v-if="featured.length>1" class="archive-hero-controls"><button aria-label="上一部精选" @click="move(-1)"><ChevronLeft :size="23"/></button><span>{{String(featured.findIndex(a=>a.id===hero.id)+1).padStart(2,'0')}} / {{String(featured.length).padStart(2,'0')}}</span><button aria-label="下一部精选" @click="move(1)"><ChevronRight :size="23"/></button></div>
 <button class="archive-scroll" aria-label="浏览馆藏" @click="go(1)"><ArrowDown :size="20"/></button>
</section>
<section v-if="!albums.length" class="archive-start">
 <div>
  <p class="archive-index-label">馆藏索引 / The collection</p>
  <h1>Selected works</h1>
  <p role="status">{{ loading ? '正在读取作品目录…' : error ? '暂时无法读取馆藏，请刷新作品目录。' : '馆藏还是空的。生成第一组画面，开启你的电影专辑。' }}</p>
  <button v-if="!loading" class="archive-create" @click="emit('create')">开始创作 <ArrowUpRight :size="20"/></button>
 </div>
 <svg viewBox="0 0 500 400" aria-hidden="true">
  <defs>
   <pattern id="perfs" width="24" height="20" patternUnits="userSpaceOnUse"><rect x="5" y="5" width="14" height="10" rx="2" fill="var(--paper)"/></pattern>
   <clipPath id="frame"><rect x="32" y="80" width="436" height="240" rx="4"/></clipPath>
  </defs>
  <g transform="rotate(-9 250 200)">
   <rect x="20" y="50" width="460" height="300" rx="9" fill="var(--ink)"/>
   <path fill="url(#perfs)" d="M28 60h444v20H28zM28 320h444v20H28z"/>
   <g clip-path="url(#frame)">
    <rect width="500" height="340" fill="var(--soft)"/>
    <circle cx="322" cy="188" r="81" fill="var(--pop)"/>
    <path fill="var(--accent)" opacity=".5" d="M0 210L126 134 224 217 271 185 380 246 500 176V340H0Z"/>
    <path fill="var(--accent)" d="M0 157Q165 277 308 234T500 144V340H0Z"/>
    <path fill="var(--ink)" d="M0 210Q119 237 233 285Q388 246 500 187V340H0Z"/>
    <path fill="var(--paper)" d="M149 320Q202 279 303 261Q354 251 307 245Q400 249 316 267Q251 283 246 320Z"/>
    <path stroke="var(--ink)" stroke-width="3" fill="none" d="M186 133q12 0 17 8q5-8 17-8m4-14q8 0 12 6q3-6 11-6"/>
   </g>
  </g>
 </svg>
</section>
<section v-else id="archive-index" class="archive-index"><div class="archive-index-head"><div><p class="archive-index-label">馆藏索引 / The collection</p><h2>Selected works</h2></div><div class="archive-index-count">{{albums.length}} 部专辑<br>{{assets.length}} 个已读取画面</div></div>
<div class="archive-index-tools"><div class="album-search"><Search :size="19"/><input id="search" aria-label="搜索专辑" @keydown.esc="search='';page=1" v-model="search" @input="page=1" type="search" placeholder="搜索专辑"><button v-if="search" aria-label="清空搜索" @click="search='';page=1"><X :size="15"/></button></div><button class="archive-all" @click="emit('browse')">浏览所有画面 <ArrowUpRight :size="17"/></button></div>
<div v-if="!rows.length" class="archive-empty" role="status">没有匹配的专辑。<button @click="search='';page=1">显示全部专辑</button></div>
<div class="archive-albums"><article v-for="album in rows" :key="album.id" class="archive-album"><button class="archive-cover" :aria-label="'进入专辑 '+album.title" @click="emit('album',album.id,$event.currentTarget)"><img v-if="galleryPreview(album.cover)" :src="galleryPreview(album.cover)" @error="coverError($event,album.cover)" :alt="album.title" loading="lazy" decoding="async"><span v-else>{{album.count===null?'打开读取 HF 作品':'预览不可用'}}</span><span class="archive-cover-arrow"><ArrowUpRight :size="22"/></span></button><div class="archive-album-caption"><div><h3>{{album.title}}</h3><p>{{album.subtitle}} <span v-if="album.video">/ {{album.video}} 部视频</span></p></div><span>{{album.count===null?'待读取':String(album.count).padStart(2,'0')+' 帧'}}</span></div></article></div>
<footer v-if="pages>1" class="archive-pages"><span>专辑 {{Math.min(page,pages)}} / {{pages}}</span><div><button aria-label="上一页专辑" :disabled="page<=1" @click="go(page-1)"><ChevronLeft/></button><button aria-label="下一页专辑" :disabled="page>=pages" @click="go(page+1)"><ChevronRight/></button></div></footer>
</section>
<footer class="archive-footer"><span>Digital Film Archive</span><span>HF 作品目录 · 按需读取原始作品</span></footer>
</main>
</template>
