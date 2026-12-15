import { ContextLesson } from '@/features/training/ContextLesson'
import { PipelineDownload, TrainingActions, TrainingWorkflow } from '@/features/training'
import { ConfigPanel, openTrainingSettings } from '@/components/layout/ConfigPanel'
import { PageHeader } from '@/components/layout/PageHeader'
import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { Sparkles, Play, Square, RefreshCw } from 'lucide-react'
import { api } from '@/api/client'
import type { DiffusionConfig, DiffusionJob, DiffusionPreflight } from '@/api/diffusion-types'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select } from '@/components/ui/select'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { ModelDownload } from '@/components/models/ModelDownload'
import { RequestError } from '@/components/RequestError'
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import { defaults } from '@/features/diffusion/configuration'

export function DiffusionStudio(){
  const {i18n}=useTranslation();const ru=i18n.language.startsWith('ru');const l=(a:string,b:string)=>ru?a:b
  const [c,setC]=useState<DiffusionConfig>(defaults),[kind,setKind]=useState<'image'|'text'>('image'),[tab,setTab]=useState('train')
  const [report,setReport]=useState<{key:string;value:DiffusionPreflight}|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),[selected,setSelected]=useState(''),[image,setImage]=useState('')
  const revision=useRef(0),mounted=useRef(true),resultRef=useRef<HTMLDivElement>(null)
  useEffect(()=>{mounted.current=true;return()=>{mounted.current=false;revision.current++}},[])
  const catalog=useQuery({queryKey:['diffusion','catalog'],queryFn:api.diffusionCatalog})
  const history=useQuery({queryKey:['diffusion','jobs'],queryFn:api.diffusionJobs,refetchInterval:3000})
  const job=useQuery({queryKey:['diffusion','job',selected],queryFn:()=>api.diffusionJob(selected),enabled:!!selected,refetchInterval:q=>q.state.data?.running?1000:3000})
  const model=catalog.data?.models.find(m=>m.id===c.model_id)
  const nativeImage = model?.kind==='image' && !model.repo_id
  const consistency = model?.family==='native_consistency'
  const operation=tab==='train'?'train':'generate'
  const config={...c,operation} as DiffusionConfig;const key=JSON.stringify(config)
  const keyRef=useRef(key);keyRef.current=key
  const ready=report?.key===key&&report.value.ready
  useEffect(()=>{if(job.data?.run_id===selected)resultRef.current?.scrollIntoView?.({behavior:'smooth',block:'start'})},[selected,job.data?.run_id])
  const active=job.data?.running||['initializing','running'].includes(job.data?.metrics.status??'')
  function update(patch:Partial<DiffusionConfig>){revision.current++;setReport(null);setC(value=>({...value,...patch}));setError('')}
  function choose(id:string){
    const next=catalog.data?.models.find(row=>row.id===id);if(!next)return
    revision.current++;setReport(null);setError('')
    // Keep comparisons on the same split and seed. Weights belong to one objective.
    const compare=nativeImage && next.kind==='image' && !next.repo_id
    const base=compare ? {...c,model_path:'',adapter_path:'',resume_from_checkpoint:''} : defaults
    setC({...base,model_id:id,noise_schedule:next.id==='native_unet'?'cosine':'linear',prompt:next.kind==='text'?'Explain diffusion models simply.':defaults.prompt,image_size:compare?c.image_size:!next.repo_id?32:next.family==='sd15'?512:1024,tuning_method:next.methods.includes('lora')?'lora':'full',sampling_steps:next.family==='native_consistency'?1:next.family==='flux'?4:20,guidance_scale:next.family==='flux'?0:7.5})
  }
  async function check(){
    setReport(null);setBusy(true);setError('');const current=key;const request=++revision.current
    try{const value=await api.diffusionPreflight(config);if(mounted.current&&request===revision.current&&keyRef.current===current)setReport({key:current,value})}
    catch(e){if(mounted.current&&request===revision.current)setError(String(e))}finally{if(mounted.current)setBusy(false)}
  }
  async function start(){
    if(!ready)return;setBusy(true);setError('')
    try{const result=await api.startDiffusion(config);if(mounted.current){setSelected(result.run_id);void history.refetch()}}
    catch(e){if(mounted.current)setError(String(e))}finally{if(mounted.current)setBusy(false)}
  }
  useEffect(()=>{
    setImage('');if(!selected||!job.data?.result?.image_path)return
    let live=true,url=''
    api.diffusionImage(selected).then(blob=>{url=URL.createObjectURL(blob);if(live)setImage(url);else URL.revokeObjectURL(url)}).catch(e=>{if(live)setError(String(e))})
    return()=>{live=false;if(url)URL.revokeObjectURL(url)}
  },[selected,job.data?.result?.image_path])
  const dataField=useRef<HTMLInputElement>(null)
  const batchField=useRef<HTMLInputElement>(null)
  const generationControls=<div className="flex flex-wrap gap-2"><Button variant="outline" disabled={busy||active} onClick={()=>void check()}>{l('Проверить данные и ресурсы','Check data and resources')}</Button><Button disabled={busy||active||!ready} onClick={()=>void start()}><Play className="h-4 w-4"/>{l('Генерировать','Generate')}</Button></div>
  const number=(field:keyof DiffusionConfig,label:string,min:number,max:number,step=1)=><Label className="block text-xs space-y-1">{label}<Input ref={field==='batch_size'?batchField:undefined} aria-label={label} type="number" min={min} max={max} step={step} value={String(c[field])} onChange={e=>update({[field]:Number(e.target.value)})}/></Label>
  function reuse(run:DiffusionJob,resume=''){
    revision.current++;const {model_id,native_size,noise_schedule,model_path,adapter_path,dataset_path,validation_path,eval_every,prompt,device,gpu_ids,image_size,seq_len,batch_size,max_steps,save_every,learning_rate,tuning_method,sampling_steps,max_new_tokens,temperature,guidance_scale,seed,cpu_offload,allow_model_code}=run.config
    setKind(catalog.data?.models.find(m=>m.id===model_id)?.kind??'image')
    setC({model_id,native_size:native_size??'tiny',noise_schedule:noise_schedule??'linear',validation_path:validation_path??'',eval_every:eval_every??50,model_path,adapter_path,dataset_path,prompt,device,gpu_ids,image_size,seq_len,batch_size,max_steps:resume?max_steps+100:max_steps,save_every,learning_rate,tuning_method,sampling_steps,max_new_tokens,temperature,guidance_scale,seed,cpu_offload,allow_model_code,resume_from_checkpoint:resume,operation:resume?'train':'generate'})
    setTab(resume?'train':'generate');setReport(null)
    if(!resume&&run.result?.export_path){
      if(model_id.startsWith('native_')||tuning_method==='full')setC(prev=>({...prev,model_path:run.result!.export_path!}))
      else setC(prev=>({...prev,adapter_path:run.result!.export_path!}))
    }
  }
  return <div className="studio-page flex h-full min-h-0 flex-col overflow-auto p-4 md:p-6 gap-5">
    <PageHeader icon={Sparkles} title="Diffusion" description={l('Генерируйте изображения и текст, обучайте небольшие модели с нуля или дообучайте готовые.','Generate images and text, train small models from scratch or fine-tune existing models.')} />
        {model && <ContextLesson area="diffusion" id={model.family}/>}
    {catalog.isError?<RequestError title={l('Каталог недоступен','Catalog unavailable')} error={catalog.error} onRetry={()=>void catalog.refetch()}/>:<div className="diffusion-grid">
    <ConfigPanel className="space-y-4 lg:sticky lg:top-0 lg:self-start lg:max-h-[calc(100vh-120px)] lg:overflow-y-auto">
      <Card><CardContent className="pt-5 space-y-4"><Label className="block text-xs">{l('Направление','Modality')}<Select aria-label="Diffusion modality" disabled={catalog.isPending} value={kind} onChange={e=>{const next=e.target.value as 'image'|'text';setKind(next);choose(next==='image'?'native_unet':'native_mdlm')}} options={[{value:'image',label:l('Изображения','Images')},{value:'text',label:'Diffusion LLM'}]}/></Label>
      <Label className="block text-xs">{l('Модель','Model')}<Select data-training-field="model" aria-label="Diffusion model" disabled={catalog.isPending} value={c.model_id} onChange={e=>choose(e.target.value)} options={(catalog.data?.models??[]).filter(m=>m.kind===kind).map(m=>({value:m.id,label:m.name}))}/></Label>
      {model&&<><p className="text-xs text-muted-foreground">{ru && model.description_ru ? model.description_ru : model.description}</p><p className="text-xs">{model.license} · <a className="text-primary underline" href={model.source} target="_blank" rel="noreferrer">{l('Источник','Source')}</a></p><p className="text-xs">{l('Обучение: ','Training: ')}{model.methods.length?model.methods.join(' / '):l('пока не подключено','not connected yet')}</p></>}
      {!model?.repo_id&&model&&<div className="space-y-2 rounded-lg border border-border p-3 text-xs"><p className="font-medium">{l('С нуля · случайные веса','From scratch · random weights')}</p><p className="text-muted-foreground">{l('Предобученные веса не скачиваются. Можно начать с очень маленькой модели.','No pretrained weights are downloaded. Start with a very small model.')}</p><Label>{l('Размер модели','Model size')}<Select aria-label="Native diffusion size" disabled={tab==='generate'&&!!c.model_path} value={c.native_size??'tiny'} onChange={e=>update({native_size:e.target.value as 'nano'|'tiny'|'small'})} options={[{value:'nano',label:'Nano'},{value:'tiny',label:'Tiny'},{value:'small',label:'Small'}]}/></Label>{tab==='generate'&&!!c.model_path&&<p className="text-muted-foreground">{l('Размер берётся из экспорта; preflight покажет точное число параметров.','Architecture size is restored from the export; preflight shows its parameter count.')}</p>}</div>}
      {!!model?.repo_id&&<ModelDownload key={c.model_id} diffusionModelId={c.model_id} auto={!c.model_path} onReady={path=>{if(!c.model_path)update({model_path:path})}}/>}
      <Label className="block text-xs">{l('Папка весов / экспорт','Weights directory / export')}<Input aria-label="Diffusion model path" value={c.model_path} onChange={e=>update({model_path:e.target.value})}/></Label>
      {!!model?.repo_id&&<Label className="block text-xs">{l('Папка LoRA (необязательно)','LoRA directory (optional)')}<Input aria-label="Diffusion adapter path" value={c.adapter_path} onChange={e=>update({adapter_path:e.target.value})}/></Label>}
      {model?.family==='llada'&&<Label className="flex items-start gap-2 text-xs"><input type="checkbox" checked={c.allow_model_code} onChange={e=>update({allow_model_code:e.target.checked})}/>{l('Разрешить выполнение кода скачанной модели LLaDA. Он получает доступ к файлам и устройству.','Allow downloaded LLaDA model code to execute with access to local files and hardware.')}</Label>}
      <Label className="block text-xs">{l('Устройство','Device')}<Select aria-label="Diffusion device" value={c.device} onChange={e=>update({device:e.target.value as DiffusionConfig['device']})} options={['auto','cpu','cuda'].map(value=>({value,label:value}))}/></Label>
      {c.device!=='cpu'&&<Label className="block text-xs">GPU<Input aria-label="Diffusion GPU" type="number" min={0} max={31} value={c.gpu_ids?.[0]??0} onChange={e=>update({gpu_ids:[Math.max(0,Math.floor(Number(e.target.value)||0))]})}/></Label>}
      {number('seed','Seed',0,4294967295)}
      </CardContent></Card>
    </ConfigPanel>
    <main className="min-w-0 space-y-4"><Tabs value={tab} onValueChange={value=>{revision.current++;setTab(value)}}><TabsList className="flex-wrap"><TabsTrigger value="train">{l('Запуск','Launch')}</TabsTrigger><TabsTrigger value="generate">{l('Генерация','Generate')}</TabsTrigger><TabsTrigger value="data">{l('Данные','Data')}</TabsTrigger><TabsTrigger value="history">{l('История','History')}</TabsTrigger></TabsList>
    <TabsContent value="generate"><Card><CardHeader><CardTitle>{l('Итеративное восстановление из шума','Iterative denoising')}</CardTitle></CardHeader><CardContent className="space-y-4">
      {nativeImage?<p className="text-sm text-muted-foreground">{l('Модель генерирует изображения без текстовой подсказки. Сначала обучите модель и выберите её экспорт.','This model generates images without a text prompt. Train it first and select its export.')}</p>:<Label className="block text-xs">Prompt<textarea aria-label="Diffusion prompt" className="w-full rounded border border-input bg-background p-3 min-h-24" value={c.prompt} onChange={e=>update({prompt:e.target.value})}/></Label>}
      <div className="grid sm:grid-cols-3 gap-3">{number('sampling_steps',consistency?l('Проходы модели','Model passes'):nativeImage&&model?.family!=='native_ddpm'?l('Шаги Эйлера','Euler steps'):l('Шаги denoising','Denoising steps'),1,200)}{kind==='text'?<>{number('max_new_tokens',l('Новых токенов','New tokens'),1,256)}{number('temperature','Temperature',0,2,.1)}{number('seq_len',l('Лимит токенов','Token budget'),16,512)}</>:<>{!nativeImage&&<>{number('image_size',l('Размер изображения','Image size'),16,1024,8)}{number('guidance_scale','Guidance scale',0,30,.5)}</>}</>}</div>
      {consistency && <p className="text-xs text-muted-foreground">{l('Начните с одного прохода. При двух и более проходах модель повторно добавляет шум и уточняет результат.','Start with one pass. Each additional pass adds noise and refines the result.')}</p>}
      {kind==='image'&&!!model?.repo_id&&<Label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={c.cpu_offload} onChange={e=>update({cpu_offload:e.target.checked})}/>CPU offload</Label>}
      </CardContent></Card></TabsContent>
    <TabsContent value="train"><TrainingWorkflow
        model={model?.name??c.model_id}
        data={c.dataset_path}
        verification={busy&&!ready?'checking':ready?'passed':report?.key===key?'failed':'pending'}
        running={!!active}
        onConfigure={openTrainingSettings}
        onData={model?.methods.length?()=>dataField.current?.focus():undefined}
        unavailable={model && !model.methods.length ? l('Для этой модели откройте «Генерация».','Open Generate to use this model.') : undefined}
        parameters={`Batch ${c.batch_size} · ${i18n.t('training.max_steps')} ${c.max_steps}`}
        onParameters={model?.methods.length?()=>batchField.current?.focus():undefined}
        actions={<><TrainingActions
          onCheck={check} onStart={start}
          busy={busy} running={!!active} ready={ready} checkDisabled={!model?.methods.length || !c.dataset_path}
        />
        {model && !model.repo_id && <PipelineDownload kind="diffusion" config={config} disabled={!c.dataset_path || busy}/>}
        </>}
      /><Card><CardHeader><CardTitle>{l('Обучение diffusion-модели','Train a diffusion model')}</CardTitle></CardHeader><CardContent className="space-y-4">
      {!model?.methods.length?<p role="status">{l('Для этой модели доступна генерация. Выберите модель с full/LoRA для обучения.','Generation is available for this model. Select a model with full/LoRA support to train.')}</p>:<>
      <Label className="block text-xs">{l('Датасет: локальный JSONL / TXT или папка изображений','Dataset: local JSONL / TXT or image folder')}<Input ref={dataField} aria-label="Diffusion dataset" value={c.dataset_path} onChange={e=>update({dataset_path:e.target.value})}/></Label>
      {!model.repo_id&&<div className="space-y-3 rounded-lg border border-border p-3"><Label className="block text-xs">{l('Отдельный validation-датасет (необязательно)','Held-out validation dataset (optional)')}<Input aria-label="Diffusion validation dataset" value={c.validation_path??''} onChange={e=>update({validation_path:e.target.value})}/></Label>{c.validation_path&&number('eval_every',l('Проверка каждые N шагов','Evaluate every N steps'),1,100000)}<p className="text-xs text-muted-foreground">{l('Отдельные данные, которых нет в обучении. Оцениваем до 64 примеров: фиксированный шум для изображений и полностью скрытый ответ для текста. Это проверка denoising, а не оценка красоты изображений или качества языка.','Use separate examples absent from training. Evaluates up to 64 examples: fixed image noise or fully masked text targets. This measures denoising, not image aesthetics or language quality.')}</p></div>}
      <Select aria-label="Diffusion tuning" value={c.tuning_method} onChange={e=>update({tuning_method:e.target.value as 'full'|'lora'})} options={model.methods.map(value=>({value,label:value==='full'?l('Полные веса','Full weights'):'LoRA'}))}/>
      <div className="grid sm:grid-cols-3 gap-3">{number('batch_size','Batch size',1,32)}{number('max_steps',l('Optimizer steps','Optimizer steps'),1,100000)}{number('learning_rate','Learning rate',.0000001,.01,.00001)}{number('save_every',l('Checkpoint каждые N шагов','Checkpoint every N steps'),1,100000)}{kind==='text'?number('seq_len',l('Длина последовательности','Sequence length'),16,512):number('image_size',l('Размер изображения','Image size'),16,nativeImage?128:1024,8)}</div>
      <Label className="block text-xs">{l('Продолжить checkpoint (необязательно)','Resume checkpoint (optional)')}<Input aria-label="Diffusion resume checkpoint" value={c.resume_from_checkpoint} onChange={e=>update({resume_from_checkpoint:e.target.value})}/></Label>
      {model.family==='native_ddpm'&&<Label className="block text-xs">Noise schedule<Select aria-label="Diffusion noise schedule" value={c.noise_schedule??'linear'} onChange={e=>update({noise_schedule:e.target.value as 'linear'|'cosine'})} options={['linear','cosine'].map(value=>({value,label:value}))}/></Label>}
      <p className="text-xs text-muted-foreground">{kind==='text'
        ? l('Модель восстанавливает скрытые целевые токены. Промпт и заполнители исключены из loss.','The model reconstructs masked targets. Prompt and padding are excluded from loss.')
        : model.repo_id ? l('В SD 1.5 обучается только U-Net.','Only the U-Net trains in SD 1.5.')
        : consistency ? l('На проверке измеряем согласованность прогнозов на соседних уровнях шума.','Validation compares predictions at adjacent noise levels.')
        : model.family==='native_ddpm' ? l('DDPM предсказывает добавленный шум.','DDPM predicts the added noise.')
        : l('На проверке измеряем среднеквадратичную ошибку скорости. Сравнивайте изображения при одинаковом seed.','Validation measures velocity MSE. Compare samples with the same seed.')}</p>
      </>}
      </CardContent></Card></TabsContent>
    <TabsContent value="data"><Card><CardHeader><CardTitle>{l('Подготовьте данные','Prepare data')}</CardTitle></CardHeader><CardContent className="space-y-4 text-sm"><p>{l('Изображения: JSONL с image и caption. Пути — относительно файла. Для локальных моделей с нуля подойдёт папка PNG/JPEG/WebP. Подписи не нужны.','Images: JSONL with image and caption, paths relative to the file. Native image models also accept PNG/JPEG/WebP folders without captions.')}</p><pre className="rounded bg-muted p-3 overflow-auto">{'{"image":"frames/0.png","caption":"a red square"}'}</pre><p>{l('Текст: TXT по примеру на строку, JSONL с text для pretraining или prompt/response для SFT.','Text: TXT with one example per line, JSONL with text for pretraining or prompt/response for SFT.')}</p><pre className="rounded bg-muted p-3 overflow-auto">{'{"prompt":"Color: ","response":"red"}\n{"text":"A diffusion model learns to denoise."}'}</pre><p className="text-muted-foreground">{l('Лимит загрузчика: 100 MB / 50 000 примеров; большие датасеты делите на части. Потеря train не заменяет отдельную проверку качества.','Loader limit: 100 MB / 50,000 examples; shard larger datasets. Training loss is not a held-out quality evaluation.')}</p><Button disabled={busy} variant="outline" onClick={async()=>{setBusy(true);try{const data=await api.diffusionExamples();update({dataset_path:kind==='image'?data.image_dataset:data.text_dataset,validation_path:(kind==='image'?data.image_validation:data.text_validation)??'',...(kind==='text'?{prompt:'Color: ',max_new_tokens:11}:{})});setTab('train')}catch(e){setError(String(e))}finally{setBusy(false)}}}>{l('Подготовить синтетический пример','Prepare synthetic example')}</Button></CardContent></Card></TabsContent>
    <TabsContent value="history"><div className="space-y-3">{history.isError&&<RequestError title={l('История недоступна','History unavailable')} error={history.error} onRetry={()=>void history.refetch()}/>}<Button variant="outline" size="sm" onClick={()=>void history.refetch()}><RefreshCw className="h-4 w-4"/>{l('Обновить','Refresh')}</Button>{history.data?.runs.map(run=><Card key={run.run_id}><CardContent className="pt-4 space-y-2"><p className="text-sm font-mono break-all">{run.run_id}</p><p className="text-xs text-muted-foreground">{run.config.model_id} · {run.config.operation} · {run.metrics.status}</p><div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" onClick={()=>setSelected(run.run_id)}>{l('Открыть','Open')}</Button>{run.result?.export_path&&<Button size="sm" variant="outline" onClick={()=>reuse(run)}>{l('Использовать для генерации','Use for generation')}</Button>}{run.checkpoints.length>0&&<Button size="sm" variant="outline" disabled={run.running} onClick={()=>reuse(run,run.checkpoints.at(-1)!)}>{l('Продолжить checkpoint','Resume checkpoint')}</Button>}</div></CardContent></Card>)}{history.data?.runs.length===0&&<p className="text-sm text-muted-foreground">{l('Запусков пока нет','No diffusion jobs yet')}</p>}</div></TabsContent>
    </Tabs>
    {(tab==='train'||tab==='generate')&&<div className="space-y-3">{tab==='generate'&&generationControls}{busy&&<p role="status" className="text-xs">{l('Выполняется операция…','Working…')}</p>}{report?.key===key&&<Card><CardContent className="pt-4 space-y-2 text-xs"><p className="font-medium">{report.value.ready?l('Проверка пройдена','Preflight passed'):l('Нужны исправления','Action needed')}</p>{report.value.checks.map((text,index)=><p key={index} className="whitespace-pre-wrap break-words">{text}</p>)}<p>{l('Параметров','Parameters')}: {report.value.resources.parameters?.toLocaleString()??'—'}</p><p>{report.value.resources.device}{report.value.resources.gpu_name?` · ${report.value.resources.gpu_name}`:''} · RAM {report.value.resources.free_ram_gib} GiB · VRAM {report.value.resources.free_vram_gib??'—'} GiB</p><p>{l('Оценка памяти','Estimated memory')}: {report.value.resources.estimated_memory_gib.join('–')} GiB · {l('Диск','Disk')}: {report.value.resources.disk_gib} GiB</p><p className="text-muted-foreground">{l('Оценка приблизительная. ETA появится после реальных шагов обучения; качество генерации нужно оценивать отдельно.','Approximate estimate. ETA appears after measured training steps; generation quality requires separate evaluation.')}</p></CardContent></Card>}</div>}
    {error&&<p role="alert" className="text-sm text-destructive whitespace-pre-wrap">{error}</p>}
    {job.isError&&<RequestError title={l('Результат недоступен','Result unavailable')} error={job.error} onRetry={()=>void job.refetch()}/>}
    {job.data&&<Card ref={resultRef}><CardHeader><CardTitle className="text-sm break-all">{job.data.run_id}</CardTitle><p className="text-xs text-muted-foreground">{catalog.data?.models.find(row=>row.id===job.data?.config.model_id)?.name??job.data.config.model_id} · {job.data.config.operation}</p></CardHeader><CardContent className="space-y-3"><p role="status" className="text-sm">{job.data.metrics.status}{job.data.config.operation==='train'?` · ${job.data.metrics.current_step??0}/${job.data.metrics.total_steps??'—'} · loss ${job.data.metrics.current_loss?.toFixed(5)??'—'} · ETA ${job.data.metrics.eta_seconds!=null?Math.round(job.data.metrics.eta_seconds)+' s':'—'}`:` · seed ${job.data.result?.seed??job.data.config.seed??'—'}`}</p>{active&&<Button variant="outline" disabled={busy} onClick={async()=>{setBusy(true);try{await api.stopDiffusion(selected);void job.refetch();void history.refetch()}catch(e){setError(String(e))}finally{setBusy(false)}}}><Square className="h-4 w-4"/>{l('Остановить','Stop')}</Button>}{job.data.metrics.parameters!=null&&<p className="text-xs text-muted-foreground">{job.data.metrics.parameters.toLocaleString()} {l('параметров','parameters')} · {job.data.metrics.gpu_name??'CPU'} · {job.data.metrics.steps_per_second?.toFixed(2)} steps/s · PyTorch alloc/reserved {job.data.metrics.peak_allocated_gib?.toFixed(3)}/{job.data.metrics.peak_reserved_gib?.toFixed(3)} GiB</p>}{!!job.data.metrics.validation_history?.length&&<div className="rounded-lg border border-border p-3 space-y-2"><p className="text-xs">{l('Отдельная проверка','Held-out validation')} · {job.data.metrics.validation_metric} · {job.data.metrics.validation_examples} {l('примеров','examples')} · {job.data.metrics.validation_history.at(-1)!.loss.toFixed(5)}</p><div className="h-40"><ResponsiveContainer width="100%" height="100%"><LineChart data={job.data.metrics.validation_history}><XAxis dataKey="step"/><YAxis/><Tooltip/><Line name={l('Validation loss','Validation loss')} type="linear" dataKey="loss" stroke="#b91c1c" strokeDasharray="5 3" dot isAnimationActive={false}/></LineChart></ResponsiveContainer></div></div>}{job.data.metrics.error&&<pre role="alert" className="text-xs text-destructive whitespace-pre-wrap">{job.data.metrics.error}</pre>}{!!job.data.metrics.loss_history?.length&&<div className="h-48"><ResponsiveContainer width="100%" height="100%"><LineChart data={job.data.metrics.loss_history.map((loss,index)=>({step:index+1,loss}))}><XAxis dataKey="step"/><YAxis/><Tooltip/><Line type="monotone" dataKey="loss" stroke="#d73535" dot={false} isAnimationActive={false}/></LineChart></ResponsiveContainer></div>}{job.data.result?.text!=null&&<pre className="rounded bg-muted p-4 whitespace-pre-wrap break-words">{job.data.result.text||l('(пустой текст)','(empty text)')}</pre>}{image&&<img src={image} alt={l('Результат diffusion','Diffusion result')} className="max-w-full max-h-[640px] rounded-lg border border-border"/>}{job.data.result?.export_path&&<><p className="text-xs break-all">{job.data.result.export_path}</p><Button variant="outline" onClick={()=>reuse(job.data!)}>{l('Использовать для генерации','Use for generation')}</Button></>}</CardContent></Card>}
    </main></div>}
  </div>
}
