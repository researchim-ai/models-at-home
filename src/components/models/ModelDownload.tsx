import {useEffect,useRef,useState} from 'react'
import {useTranslation} from 'react-i18next'
import {api} from '@/api/client'
import type {ModelDownloadRequest,ModelDownloadStatus} from '@/api/model-download-types'
import {Button} from '@/components/ui/button'

const bytes=(n=0)=>n>=1024**3?`${(n/1024**3).toFixed(2)} GB`:`${(n/1024**2).toFixed(1)} MB`
export function ModelDownload({repoId='',revision='',worldModelId='',diffusionModelId='',game='Breakout',auto=false,onReady}:{repoId?:string;revision?:string;worldModelId?:string;diffusionModelId?:string;game?:string;auto?:boolean;onReady?:(path:string)=>void}){
  const {i18n}=useTranslation();const ru=i18n.language.startsWith('ru')
  const [state,setState]=useState<ModelDownloadStatus|null>(null),[error,setError]=useState(''),[retry,setRetry]=useState({key:'',count:0}),[cancelling,setCancelling]=useState(false)
  const ready=useRef(onReady);ready.current=onReady
  const key=JSON.stringify({repo_id:repoId.trim(),revision,world_model_id:worldModelId,diffusion_model_id:diffusionModelId,game})
  const valid=!!diffusionModelId||!!worldModelId||!!repoId.trim()
  useEffect(()=>{
    setState(null);setError('');setCancelling(false)
    if(!valid)return
    let live=true,timer:ReturnType<typeof setTimeout>|undefined
    const accept=(value:ModelDownloadStatus)=>{
      if(!live)return
      setState(value)
      if(value.status==='ready'&&value.path)ready.current?.(value.path)
      if(value.status==='queued'||value.status==='downloading')timer=setTimeout(()=>{void api.modelDownloadStatus(value.id).then(accept).catch(fail)},1000)
    }
    const fail=(e:unknown)=>{if(live)setError(String(e))}
    const request=JSON.parse(key) as ModelDownloadRequest
    void api.ensureModelDownload({...request,start:auto||retry.key===key}).then(accept).catch(fail)
    return()=>{live=false;if(timer)clearTimeout(timer)}
  },[key,auto,retry,valid])
  if(!valid)return null
  const active=state?.status==='queued'||state?.status==='downloading'
  const done=state?.status==='ready'
  const text=!state&&!error?(ru?'Проверка файлов и подготовка загрузки…':'Checking files and preparing download…'):done?(ru?'Веса скачаны на диск':'Model files downloaded'):state?.status==='queued'?(ru?'Ожидает очереди':'Queued'):active?(ru?'Скачивание модели…':'Downloading model…'):state?.status==='cancelled'?(ru?'Скачивание отменено':'Download cancelled'):(ru?'Веса ещё не скачаны':'Model files not downloaded')
  const percent=state?.total_bytes?Math.min(100,Math.round((state.completed_bytes??0)/state.total_bytes*100)):0
  return <div className="space-y-2 rounded-lg border border-border p-3 text-xs" aria-label={ru?'Загрузка модели':'Model download'}>
    <p role="status">{text}</p>
    {active&&<><progress aria-label={ru?'Прогресс скачивания':'Download progress'} className="w-full accent-primary" max={100} value={percent}/><p>{state.completed_files??0}/{state.total_files??0} {ru?'файлов':'files'} · {bytes(state.completed_bytes)}/{bytes(state.total_bytes)}</p><p className="break-all">{state.current_file}</p><p className="text-muted-foreground">{ru?'Объём обновляется после каждого завершённого файла.':'Size updates after each completed file.'}</p></>}
    {done&&<p className="break-all text-muted-foreground">{state.path}</p>}
    {(error||state?.error)&&<p role="alert" className="text-destructive whitespace-pre-wrap">{error||state?.error}</p>}
    {!active&&!done&&(!!state||!!error)&&<Button size="sm" variant="outline" onClick={()=>setRetry(v=>({key,count:v.count+1}))}>{ru?'Скачать / повторить':'Download / retry'}</Button>}
    {active&&<Button size="sm" variant="outline" disabled={cancelling} onClick={async()=>{setCancelling(true);try{await api.cancelModelDownload(state.id)}catch(e){setError(String(e));setCancelling(false)}}}>{cancelling?(ru?'Остановка после текущего файла…':'Stopping after current file…'):(ru?'Остановить скачивание':'Stop download')}</Button>}
    <p className="text-muted-foreground">{ru?'Веса хранятся в локальном Hugging Face cache. Скачивание не загружает модель в GPU.':'Files use the local Hugging Face cache. Downloading does not load the model into GPU memory.'}</p>
  </div>
}
