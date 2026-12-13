import { CosmosEnvironment } from '@/components/world/CosmosEnvironment'
import { cosmosInputErrors } from '@/api/cosmos-inputs'
import { ModelDownload } from '@/components/models/ModelDownload'
import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { WorldResources } from '@/components/world/WorldResources'
import { api } from '@/api/client'
import { useGpuInfo, useRunLogs } from '@/api/hooks'
import { LocalWorldPlay } from '@/pages/LocalWorldPlay'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select } from '@/components/ui/select'

export function WorldFoundationModels({gpuId,onGpuChange}:{gpuId:number;onGpuChange:(id:number)=>void}){
  const catalog=useQuery({queryKey:['world','foundation','models'],queryFn:api.worldFoundationModels})
  const {data:gpu}=useGpuInfo()
  const [model,setModel]=useState('')
  const [autoDownload,setAutoDownload]=useState(false)
  const info=catalog.data?.models.find(m=>m.id===model)
  return <div className="space-y-4">
    <Card><CardHeader><CardTitle>Встроенные локальные world models</CardTitle></CardHeader><CardContent className="space-y-3">
      <p className="text-sm text-muted-foreground">Выберите модель — pretrained-веса начнут скачиваться автоматически. Прогресс и ошибки доступа появятся ниже. DIAMOND работает встроенным кодом Studio, без облачного inference и отдельного приложения.</p>
      {catalog.isError&&<p role="alert" className="text-destructive">Не удалось получить каталог.</p>}
      <div className="grid gap-3 sm:grid-cols-[1fr_150px]"><Label className="text-xs">Модель<Select aria-label="Foundation model" value={model} options={[{value:'',label:'Выберите модель — веса скачаются автоматически'},...(catalog.data?.models??[]).map(m=>({value:m.id,label:m.name}))]} onChange={e=>{setModel(e.target.value);setAutoDownload(true)}} /></Label><Label className="text-xs">GPU<Select aria-label="Foundation GPU" value={String(gpuId)} onChange={e=>onGpuChange(Number(e.target.value))} options={gpu?.gpus.length?gpu.gpus.map(g=>({value:String(g.id),label:`GPU ${g.id}`})):[{value:'0',label:'GPU 0'}]} /></Label></div>
      {info&&<div className="space-y-1 text-xs text-muted-foreground"><p>{info.description}</p><p>{info.requirements}</p><p>Лицензия: {info.license}</p><a href={info.source} target="_blank" rel="noreferrer" className="text-primary underline">Источник модели</a></div>}
    </CardContent></Card>
    {model&&(model.startsWith('diamond')?<LocalWorldPlay key={`${model}:${gpuId}`} modelId={model} gpuId={gpuId} autoDownload={autoDownload}/>:<CosmosLocal key={model} modelId={model} gpuId={gpuId} autoDownload={autoDownload} domains={catalog.data?.domains??{}}/>)}
  </div>
}

type Report=Awaited<ReturnType<typeof api.preflightFoundation>>
export function CosmosLocal({modelId,gpuId,domains,autoDownload}:{modelId:string;gpuId:number;domains:Record<string,number>;autoDownload:boolean}){
  const [resourceBlocked,setResourceBlocked]=useState(false)
  const [c,setC]=useState({task:'text2video',prompt:'',negative_prompt:'',model_path:'',num_frames:49,height:256,width:448,inference_steps:20,guidance_scale:6,cpu_offload:true,domain:'umi'})
  const [image,setImage]=useState(''),[actions,setActions]=useState('[]'),[busy,setBusy]=useState(false),[error,setError]=useState(''),[job,setJob]=useState<string|null>(null)
  const [report,setReport]=useState<{key:string;value:Report}|null>(null),[video,setVideo]=useState('')
  const imageVersion=useRef(0)
  const inputErrors=cosmosInputErrors(c,image,actions,domains)
  const payload=()=>({...c,model_id:modelId,image_base64:c.task==='text2video'?'':image,actions:c.task==='forward_dynamics'?JSON.parse(actions):[],gpu_ids:[gpuId]})
  const key=JSON.stringify({c,image,actions,gpuId,modelId}),latest=useRef(key);latest.current=key
  const alive=useRef(true);useEffect(()=>{alive.current=true;return()=>{alive.current=false}},[])
  const patch=(p:Partial<typeof c>)=>setC(old=>({...old,...p}))
  const metrics=useQuery({queryKey:['world','foundation','metrics',job],queryFn:()=>api.runMetrics(job!),enabled:!!job,refetchInterval:1500})
  const logs=useRunLogs(job)
  const result=useQuery({queryKey:['world','foundation','result',job],queryFn:()=>api.foundationResult(job!),enabled:!!job&&metrics.data?.metrics?.status==='completed'})
  useEffect(()=>{let live=true,url='';setVideo('');if(job&&result.data?.video_path)api.foundationVideo(job).then(blob=>{if(live){url=URL.createObjectURL(blob);setVideo(url)}}).catch(e=>{if(live)setError(String(e))});return()=>{live=false;if(url)URL.revokeObjectURL(url)}},[job,result.data?.video_path])
  const active=!!job&&!['completed','error','stopped'].includes(metrics.data?.metrics?.status??'initializing')
  async function check(){if(inputErrors.length||busy||active)return;setBusy(true);setError('');setReport(null);try{const value=await api.preflightFoundation(payload());if(alive.current&&latest.current===key)setReport({key,value})}catch(e){if(alive.current)setError(String(e))}finally{if(alive.current)setBusy(false)}}
  async function launch(){if(inputErrors.length||busy||active||resourceBlocked||report?.key!==key||!report.value.ready)return;setBusy(true);setError('');try{const r=await api.generateFoundation(payload());if(alive.current)setJob(r.run_id)}catch(e){if(alive.current)setError(String(e))}finally{if(alive.current)setBusy(false)}}
  return <div className="grid gap-4 xl:grid-cols-2"><Card><CardHeader><CardTitle>Cosmos · локальная генерация</CardTitle></CardHeader><CardContent className="space-y-3">
    <p className="text-xs text-muted-foreground">Дополнительный крупный локальный pipeline. Для обязательных guardrail-весов требуется доступ Hugging Face. Все вычисления выполняются локально.</p>
    <p className="text-sm">{c.task==='text2video'?'Для генерации по тексту заполните описание мира. Начальный кадр не нужен.':c.task==='image2video'?'Опишите, что должно происходить, и добавьте начальный кадр.':'Добавьте описание, начальный кадр и последовательность действий для выбранного embodiment.'}</p>
    <Label className="block text-xs">Задача<Select aria-label="Cosmos task" disabled={busy||active} value={c.task} onChange={e=>{imageVersion.current++;setImage('');patch({task:e.target.value,height:256,guidance_scale:e.target.value==='forward_dynamics'?1:6})}} options={[{value:'text2video',label:'Текст → видео'},{value:'image2video',label:'Кадр → видео'},{value:'forward_dynamics',label:'Кадр + действия → будущее'}]}/></Label>
    <Label className="block space-y-1 text-xs">Описание мира · обязательно<textarea aria-label="World prompt" aria-required="true" placeholder="Например: A robot arm gently pushes a red cube across a wooden table. Fixed camera, natural lighting." disabled={busy||active} value={c.prompt} onChange={e=>patch({prompt:e.target.value})} className="w-full min-h-24 bg-background rounded border border-input p-3"/></Label>
    <Button variant="outline" disabled={busy||active} onClick={()=>patch({prompt:'A robot arm gently pushes a red cube across a wooden table. Fixed camera, natural lighting.'})}>Подставить пример описания</Button>
    <Label className="block text-xs">Локальная папка snapshot<Input value={c.model_path} disabled={busy||active} onChange={e=>patch({model_path:e.target.value})}/></Label>
    {c.task!=='text2video'&&<Label className="block text-xs">Начальный кадр<Input aria-label="Начальный кадр" aria-required="true" type="file" accept="image/*" disabled={busy||active} onChange={e=>{const v=++imageVersion.current;const f=e.target.files?.[0];setImage('');setError('');if(!f)return;if(f.size>14_000_000){setError('Максимум 14 MB');return}const r=new FileReader();r.onload=()=>{if(alive.current&&v===imageVersion.current)setImage(String(r.result))};r.onerror=()=>{if(alive.current&&v===imageVersion.current)setError('Не удалось прочитать изображение. Выберите другой файл.')};r.readAsDataURL(f)}}/></Label>}
    {c.task==='forward_dynamics'&&<><Label className="block text-xs">Embodiment<Select disabled={busy||active} value={c.domain} options={Object.entries(domains).map(([value,n])=>({value,label:`${value} · ${n}D`}))} onChange={e=>patch({domain:e.target.value})}/></Label><textarea aria-label="Cosmos raw actions" value={actions} disabled={busy||active} onChange={e=>setActions(e.target.value)} className="w-full min-h-24 bg-background border border-input rounded p-3 font-mono"/><p className="text-xs">Raw actions [T,D] по контракту Cosmos; T кратно 4. Действия VLA не конвертируются автоматически.</p></>}
    <div className="grid grid-cols-2 gap-3">{(['num_frames','inference_steps','width'] as const).map(field=><Label className="text-xs" key={field}>{{num_frames:'Число кадров',inference_steps:'Шагов генерации',width:'Ширина'}[field]}<Input type="number" aria-label={field} min={field==='num_frames'?5:field==='width'?256:1} max={field==='num_frames'?241:field==='width'?1280:100} step={field==='num_frames'?4:field==='width'?16:1} disabled={busy||active} value={c[field]} onChange={e=>patch({[field]:Number(e.target.value)})}/></Label>)}<Label className="text-xs">Высота<Select disabled={busy||active} value={String(c.height)} options={(c.task==='forward_dynamics'?[256,480]:[256,480,720]).map(n=>({value:String(n),label:String(n)}))} onChange={e=>patch({height:Number(e.target.value)})}/></Label></div>
    <Label className="flex gap-2 text-xs"><input type="checkbox" checked={c.cpu_offload} disabled={busy||active} onChange={e=>patch({cpu_offload:e.target.checked})}/>CPU offload</Label>
  </CardContent></Card><Card><CardHeader><CardTitle>Проверка и результат</CardTitle></CardHeader><CardContent className="space-y-3">
    <CosmosEnvironment onReady={()=>{setReport(null);if(!inputErrors.length)void check()}}/>
    <ModelDownload worldModelId={modelId} auto={autoDownload} onReady={path=>patch({model_path:path})}/>
    <p className="text-xs text-muted-foreground">После заполнения формы нажмите «Проверить Cosmos». Эта проверка отдельно проверяет ML-окружение, CUDA и доступ к guardrail. Скачивание весов не устанавливает окружение Cosmos.</p>
    <WorldResources modelId={modelId} operation="inference" config={{...c,gpu_ids:[gpuId]}} onBlockedChange={setResourceBlocked}/>
    {inputErrors.length>0&&<div role="status" className="rounded-lg border border-border bg-muted/30 p-3 text-sm space-y-1"><p className="font-medium">Чтобы продолжить:</p><ul className="list-disc pl-5">{inputErrors.map(text=><li key={text}>{text}</li>)}</ul></div>}
    <div className="flex flex-wrap gap-2"><Button variant="outline" disabled={busy||active||inputErrors.length>0} onClick={check}>Проверить Cosmos</Button><Button disabled={busy||active||inputErrors.length>0||resourceBlocked||report?.key!==key||!report.value.ready} onClick={()=>launch()}>Сгенерировать видео</Button><Button variant="outline" disabled={!active||busy} onClick={()=>{if(job)void api.stopFoundation(job).catch(e=>setError(String(e)))}}>Остановить</Button></div>
    {error&&<p role="alert" className="text-destructive whitespace-pre-wrap">{error}</p>}
    {report?.key===key&&<div className="text-xs space-y-2"><p>Cosmos preflight: {report.value.ready?'готово':'ошибка'}</p>{report.value.checks.map((r,i)=><p key={i}>{r.name}: {r.detail}</p>)}</div>}
    {job&&<><p className="text-xs">{metrics.data?.metrics?.status} · Шаг {metrics.data?.metrics?.step??0}</p>{metrics.data?.metrics?.error&&<p className="text-destructive text-xs whitespace-pre-wrap">{metrics.data.metrics.error}</p>}<pre className="max-h-52 overflow-auto text-xs bg-muted p-3 rounded whitespace-pre-wrap">{logs.data?.stderr||logs.data?.stdout}</pre></>}
    {result.data?.model_path&&<Button variant="outline" onClick={()=>patch({model_path:result.data!.model_path!})}>Использовать скачанный snapshot</Button>}
    {video&&<video src={video} controls className="w-full rounded"/>}
    {result.data?.previews&&<div className="grid grid-cols-3 gap-2">{result.data.previews.map((src,i)=><img key={i} src={src} alt={`Cosmos preview ${i+1}`} className="rounded"/>)}</div>}
  </CardContent></Card></div>
}
