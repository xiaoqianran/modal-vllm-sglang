let sessionToken, sessionRequest

// Timeout includes response parsing; a timed-out POST may already be registered.
export async function jsonRequest(path, options = {}) {
  const {signal, timeout=30000, ...request}=options
  const controller=new AbortController()
  const abort=()=>controller.abort(signal?.reason)
  if(signal?.aborted)abort()
  else signal?.addEventListener('abort',abort,{once:true})
  const timer=setTimeout(()=>controller.abort(),timeout)
  try {
    const response=await fetch(path,{
      credentials:'same-origin',cache:'no-store',...request,signal:controller.signal,
      headers:{Accept:'application/json',...(request.headers||{})}
    })
    let body
    try{body=await response.json()}
    catch(error){
      if(controller.signal.aborted)throw error
      if(response.ok)throw Error('Studio returned invalid JSON')
    }
    if(!response.ok){
      const error=new Error(body?.error||('Local Studio request failed ('+response.status+')'))
      error.status=response.status;throw error
    }
    return body
  }catch(error){
    if(controller.signal.aborted&&!signal?.aborted){
      const e=new Error('Studio 请求超时，请检查本地服务或网络');e.name='TimeoutError';throw e
    }
    throw error
  }finally{
    clearTimeout(timer);signal?.removeEventListener('abort',abort)
  }
}

async function token(){
  if(sessionToken)return sessionToken
  if(!sessionRequest)sessionRequest=jsonRequest('/api/session').then(session=>{
    if(!session?.token)throw Error('Invalid Studio session')
    return sessionToken=session.token
  }).finally(()=>{sessionRequest=undefined})
  return sessionRequest
}
async function post(path,body,timeout=60000){
  const send=async()=>{
    const sentToken=await token()
    try{return await jsonRequest(path,{method:'POST',timeout,
      headers:{'Content-Type':'application/json','X-Studio-Token':sentToken},body:JSON.stringify(body)})}
    catch(error){if(error.status===403&&sessionToken===sentToken)sessionToken=undefined;throw error}
  }
  try{return await send()}
  catch(error){
    // 403 is the server's pre-registration auth guard. Never retry a timeout.
    if(error.status!==403)throw error
    return send()
  }
}
export const validateTask=task=>post('/api/tasks/validate',task)
export const submitTask=task=>post('/api/tasks',task)
export const resumeTask=(id,recover)=>post('/api/tasks/'+encodeURIComponent(id)+'/resume',recover?{recover:true}:{})
export const getTask=(id,options)=>jsonRequest('/api/tasks/'+encodeURIComponent(id),options)
export const getMonitor=(id,options)=>jsonRequest('/api/tasks/'+encodeURIComponent(id)+'/monitor',options)
export const getCatalog=options=>jsonRequest('/api/catalog',options)
export const getWorks=options=>jsonRequest('/api/works',options)
export const getWork=(id,options)=>jsonRequest('/api/works/'+encodeURIComponent(id),options)
export const getModels=options=>jsonRequest('/api/models',options)
export const prepareWorkInput=(work,asset,field)=>post('/api/works/'+encodeURIComponent(work)+'/input',{asset_id:asset,field},150000)
