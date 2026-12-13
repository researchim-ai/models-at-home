import {useEffect,useState} from 'react'
import {useQuery,useQueryClient} from '@tanstack/react-query'
import {useTranslation} from 'react-i18next'
import {api} from '@/api/client'
import {Button} from '@/components/ui/button'
import {Input} from '@/components/ui/input'
import {Select} from '@/components/ui/select'
import type {LabJob,LabModel} from '@/api/lab-types'

export function useCopy(){const {i18n}=useTranslation();return (ru:string,en:string)=>i18n.language.startsWith('ru')?ru:en}
export function useInventory(){return useQuery({queryKey:['lab-inventory'],queryFn:api.labInventory,refetchInterval:15000})}
export function Json({value}:{value:unknown}){return <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words rounded border border-border bg-muted p-3 text-xs font-mono">{JSON.stringify(value,null,2)}</pre>}
export function Field({label,value,onChange,type='text',min,max}:{label:string;value:string|number;onChange:(value:string)=>void;type?:string;min?:number;max?:number}){return <label className="block space-y-1 text-xs"><span>{label}</span><Input aria-label={label} value={value} type={type} min={min} max={max} onChange={e=>onChange(e.target.value)}/></label>}
export function Choice({label,value,onChange,options}:{label:string;value:string;onChange:(value:string)=>void;options:{value:string;label:string}[]}){return <label className="block space-y-1 text-xs"><span>{label}</span><Select aria-label={label} value={value} onChange={e=>onChange(e.target.value)} options={options}/></label>}
export function JsonInput({label,value,onChange}:{label:string;value:string;onChange:(value:string)=>void}){return <label className="block space-y-1 text-xs"><span>{label}</span><textarea aria-label={label} className="w-full min-h-36 rounded border border-input bg-muted p-3 font-mono" spellCheck={false} value={value} onChange={e=>onChange(e.target.value)}/></label>}
export function LocalModel({models,value,onChange,demo=true}:{models:LabModel[];value:string;onChange:(value:string)=>void;demo?:boolean}){const l=useCopy();return <div className="space-y-2"><Choice label={l('Локальная модель','Local model')} value={models.some(m=>m.path===value)?value:demo&&value==='demo'?'demo':''} onChange={onChange} options={[{value:'',label:l('Свой путь…','Custom path…')},...(demo?[{value:'demo',label:l('Учебная случайная модель · CPU','Random teaching model · CPU')}]:[]),...models.map(m=>({value:m.path,label:m.name}))]}/><Field label={l('Путь модели','Model path')} value={value} onChange={onChange}/></div>}
export function bytes(value:number){return (value/2**30).toFixed(2)+' GiB'}
export async function saveBlob(blob:Blob,name:string){const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
export function useTask(key:string){
 const client=useQueryClient();const [id,setId]=useState(()=>sessionStorage.getItem('lab-'+key)??''),[busy,setBusy]=useState(false),[error,setError]=useState('')
 const job=useQuery({queryKey:['lab-job',id],queryFn:()=>api.labJob(id),enabled:!!id,refetchInterval:q=>q.state.data?.running?1000:false})
 useEffect(()=>{if(id)sessionStorage.setItem('lab-'+key,id)},[id,key])
 useEffect(()=>{if(job.data?.metrics.status==='completed')void client.invalidateQueries({queryKey:['lab-inventory']})},[job.data?.metrics.status,client])
 async function act(fn:()=>Promise<unknown>){setBusy(true);setError('');try{await fn();await client.invalidateQueries({queryKey:['lab-inventory']})}catch(e){setError(String(e))}finally{setBusy(false)}}
 async function start(kind:Parameters<typeof api.labStart>[0],config:Record<string,unknown>){await act(async()=>setId((await api.labStart(kind,config)).run_id))}
 return {id,setId,busy,error,setError,job,start,act}
}
export function JobReport({job,onAction}:{job:LabJob|undefined;onAction:(fn:()=>Promise<unknown>)=>Promise<void>}){
 const l=useCopy(),[transfer,setTransfer]=useState<{bytes:number;total:number}|null>(null)
 useEffect(()=>window.electronAPI?.lab?.onArchiveProgress(value=>{if(value.runId===job?.run_id)setTransfer(value)}),[job?.run_id])
 if(!job)return null
 return <section className="rounded-lg border border-border bg-card p-4 space-y-3"><h2 className="font-semibold text-sm break-all">{job.run_id}</h2><p role="status">{job.metrics.status} {job.metrics.elapsed_seconds!==undefined&&`· ${job.metrics.elapsed_seconds.toFixed(1)} s`}</p>{job.metrics.error&&<p role="alert" className="text-destructive whitespace-pre-wrap">{job.metrics.error}</p>}{job.running&&<Button variant="outline" onClick={()=>void onAction(()=>api.labStop(job.run_id))}>{l('Остановить','Stop')}</Button>}{job.result&&<><div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" onClick={()=>void onAction(async()=>saveBlob(await api.labDownload(job.run_id,'result'),job.run_id+'.json'))}>{l('Скачать отчёт','Download report')}</Button>{['evaluation','benchmarking'].includes(String(job.config.task))&&<Button size="sm" variant="outline" onClick={()=>void onAction(async()=>saveBlob(await api.labDownload(job.run_id,'records'),job.run_id+'-records.jsonl'))}>{l('Все предсказания','All predictions')}</Button>}{job.config.task==='model_export'&&<Button onClick={()=>void onAction(()=>api.labSaveArchive(job.run_id))}>{l('Скачать модель ZIP','Download model ZIP')}</Button>}</div>{typeof job.result.note==='string'&&<p className="text-xs text-muted-foreground">{job.result.note}</p>}{transfer&&<p role="status" className="text-xs">{l('Сохранено','Saved')}: {(transfer.bytes/2**20).toFixed(1)} MiB {transfer.total>0&&'/ '+(transfer.total/2**20).toFixed(1)+' MiB'}</p>}<details><summary className="cursor-pointer text-xs text-muted-foreground">{l('Полный отчёт · JSON','Full report · JSON')}</summary><Json value={job.result}/></details></>}</section>
}
export function ErrorLine({message}:{message?:string}){return message?<p role="alert" className="whitespace-pre-wrap text-sm text-destructive">{message}</p>:null}

export function PairedPreview({id,index}:{id:string;index:number}){
 const [images,setImages]=useState<string[]>([]),[error,setError]=useState('')
 useEffect(()=>{let live=true;const urls:string[]=[];void Promise.all(['prediction','reference'].map(side=>api.labImage(id,index,side as 'prediction'|'reference'))).then(blobs=>{if(live){urls.push(...blobs.map(b=>URL.createObjectURL(b)));setImages(urls)}}).catch(e=>{if(live)setError(String(e))});return()=>{live=false;urls.forEach(URL.revokeObjectURL)}},[id,index])
 return error?<ErrorLine message={error}/>:<div className="grid grid-cols-2 gap-3">{images.map((src,i)=><figure key={src}><figcaption className="text-xs text-muted-foreground mb-2">{i===0?'Prediction':'Reference'}</figcaption><img src={src} alt={i===0?'Prediction preview':'Reference preview'} className="max-h-64 max-w-full rounded border border-border"/></figure>)}</div>
}
