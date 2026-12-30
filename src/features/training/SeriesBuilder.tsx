import {useLabStore} from '@/stores/labStore'
import { useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { api } from '@/api/client'
import { Field, Choice, useCopy } from '@/components/lab/Common'
import { Button } from '@/components/ui/button'
import { usePolicies } from './AlgorithmGuide'

const numbers = (s:string) => s.trim().split(/[,\s]+/).filter(Boolean).map(Number)

export function SeriesBuilder({kind,config}:{kind:'llm'|'vlm'|'vla'|'world';config:object}) {
  const l = useCopy()
  const [opened,setOpen] = useState(false)
  const c = config as Record<string,unknown>
  const control = kind==='vla' && c.architecture==='native_vla' && c.action_horizon===1
  const graph = kind==='llm' && c.stage==='pretrain' && c.model_type==='blueprint'
  const current = graph?'blueprint':String(control?(c.offline_method??'bc'):kind==='vla'||kind==='world'||c.architecture==='blueprint_vlm'?c.architecture:c.grpo_algorithm || 'grpo')
  return <details className="rounded-lg border border-border bg-card p-4" onToggle={e=>{if(e.currentTarget.open)setOpen(true)}}>
    <summary className="cursor-pointer text-sm font-semibold">{current.startsWith('blueprint')?l('Серия экспериментов · сравнить архитектуры','Experiment series · compare architectures'):l('Серия экспериментов · сравнить настройки','Experiment series · compare settings')}</summary>
    {opened && <Planner key={current+String(c.action_type)} kind={kind} config={c} current={current}/>}
  </details>
}

function Planner({kind,config,current}:{kind:string;config:Record<string,unknown>;current:string}) {
  const l = useCopy()
  const catalogMethods = usePolicies().data ?? []
  const textGraph = current==='blueprint'
  const graph = textGraph || current==='blueprint_vlm' || current==='blueprint_vla'
  const pinned = useLabStore(s=>s.baselines)
  const [picked,pick] = useState<string[]>([])
  const candidates = graph ? pinned.filter(b=>b.profile.task===kind) : []
  const architectures = candidates.filter(b=>picked.includes(b.id)).map(({name,blueprint})=>({name,blueprint}))
  const paired = architectures.length>0
  const [validation,setValidation]=useState<string>()
  const holdout = validation??String(config.val_data_path??'')
  const dialog = window.electronAPI?.dialog
  const picker = useMutation({
    mutationFn:async () => dialog?.pickFile(),
    onSuccess:result=>{
      if(result && !result.canceled && result.filePaths[0]) setValidation(result.filePaths[0])
    },
  })
  const policy = (!textGraph && kind==='llm')||(kind==='vlm' && config.architecture!=='blueprint_vlm')
  const [compare,setCompare] = useState(false)
  const compareVision = !!config.vision_component && !paired && compare
  const control = kind==='vla' && config.architecture==='native_vla' && config.action_horizon===1
  const guides = useQuery({queryKey:['training','guides'],queryFn:api.trainingGuides,enabled:control,staleTime:60000})
  const methods:{id:string;label:string;mode?:string}[] = policy?catalogMethods:control?[
    {id:'bc',label:'Behavior cloning'},
    ...Object.entries(guides.data?.vla??{}).filter(([,v])=>v.actions?.includes(String(config.action_type))).map(([id,v])=>({id,label:v.label})),
  ]:[]
  const mode = methods.find(m=>m.id===current)?.mode
  const [extra,setExtra] = useState<string[]>([])
  const [seeds,setSeeds] = useState<string>()
  const [rates,setRates] = useState<string>()
  const [subset,setSubset] = useState('')
  const [memory,setMemory] = useState('8')
  const [resource,setResource] = useState(config.device==='cpu'?'cpu':'cuda')
  const [tasks,setTasks] = useState<string[]>([])
  const [snapshot,setSnapshot] = useState('final')
  const [limit,setLimit] = useState('25')
  const [search,setSearch] = useState('')
  const [evaluate,setEvaluate] = useState(false)
  const catalog = useQuery({queryKey:['series-catalog'],queryFn:api.benchmarkCatalog,enabled:evaluate})
  const lr = String((kind==='llm' && !textGraph && config.grpo_learning_rate) || config.learning_rate || (kind==='llm'?5e-4:2e-5))
  const seed = String(config.seed ?? 42)
  const context=Math.min(2048,Number(config.seq_len??2048))
  const payload=graph ? {...config,val_data_path:holdout,...(textGraph?{liger_fused_ce:false}:{} )} : config
  const body = JSON.stringify({kind,payload,
    ...(paired?{architectures}:{}),
    ...(textGraph&&evaluate?{context_tokens:context,max_new_tokens:Math.max(16,Math.floor(context/4))}:{}),name:config.experiment_name||kind.toUpperCase(),
    resource,...(compareVision?{compare_vision:true}:{}),memory_gib:Number(memory),algorithms:[current,...extra],seeds:numbers(seeds??seed),
    learning_rates:numbers(rates??lr),sample_size:subset&&!compareVision&&!paired&&!textGraph?Number(subset):null,
    tasks:evaluate?tasks:[],snapshot,limit:limit?Number(limit):null})
  const send = useMutation({mutationFn:({body,preview}:{body:string;preview:boolean})=>api.labSeries({...JSON.parse(body),preview})})
  const ready = send.variables?.body===body && send.data
  const toggle = (ids:string[],id:string) => ids.includes(id)?ids.filter(v=>v!==id):[...ids,id]
  const needsValidation=(textGraph||paired||compareVision)&&!holdout.trim()
  const reusedFile = graph && !!holdout.trim() && holdout.trim()===String(config.data_path || config.dataset_path || '').trim()
  const blocked = needsValidation || reusedFile || picker.isPending || (evaluate && (!tasks.length || !catalog.data?.runtime.ready))
  const choices = catalog.data?.tasks.filter(t=>[t.name,t.category,t.id].join(' ').toLowerCase().includes(search.toLowerCase()))
  return <div className="mt-4 space-y-4 text-sm">
    {graph&&<fieldset className="space-y-3 rounded-lg border p-3">
      <legend className="px-1 font-medium">{l('Архитектуры','Architectures')} · {architectures.length+1}</legend>
      <p className="text-xs text-muted-foreground">{l(
        'Текущая модель участвует всегда. В Model Builder закрепите другие варианты для этой задачи. Данные, параметры и набор seed будут общими.',
        'The current model is always included. Pin other variants for this task in Model Builder. All variants share the same data, settings and seeds.')}</p>
      {candidates.map(b=><label key={b.id} className="flex items-center gap-2 rounded-md border p-2 cursor-pointer has-[:checked]:border-primary">
        <input type="checkbox" checked={picked.includes(b.id)} onChange={()=>pick(toggle(picked,b.id))}/>
        <span className="min-w-0 flex-1 truncate">{b.name}</span>
        <span className="font-mono text-xs text-muted-foreground">h={String(b.blueprint.hidden_size)} · {b.hash.slice(0,8)}</span>
      </label>)}
      {!candidates.length&&<Link className="block text-xs underline" to="/builder">{l('Открыть Model Builder','Open Model Builder')}</Link>}
      <div className="flex flex-wrap items-end gap-2">
        <div className="min-w-0 flex-1">
          <Field label={l('Отдельный файл для валидации серии','Separate series validation file')} value={holdout} onChange={setValidation}/>
        </div>
        {dialog&&<Button variant="outline" type="button" disabled={picker.isPending} onClick={()=>picker.mutate()}>
          {l('Выбрать файл','Browse files')}
        </Button>}
      </div>
      {picker.error&&<p role="alert" className="text-xs text-destructive">{picker.error.message}</p>}
      {reusedFile&&<p role="alert" className="text-xs text-destructive">{l('Этот файл используется для обучения. Выберите другой для валидации.','This file is used for training. Choose another file for validation.')}</p>}
      {needsValidation&&<p className="text-xs text-muted-foreground">{l('Для сравнения нужен отдельный файл.','Choose a separate file for comparison.')}</p>}
      {textGraph&&<p className="text-xs text-muted-foreground">{l('LLM проверяет до 20 батчей на последнем шаге. Для CPU выберите точность no в настройках модели.','LLM evaluates up to 20 batches at the final step. For CPU select no mixed precision in model settings.')}</p>}
    </fieldset>}
    {!!config.vision_component && !paired && <label className="flex items-start gap-2 rounded border p-3">
      <input type="checkbox" checked={compare} onChange={event=>setCompare(event.target.checked)}/>
      {l('Сравнить три режима для каждого seed и LR — с нуля, заморозка JEPA и дообучение JEPA. Укажите отдельный набор для валидации.',
         'Compare scratch, frozen JEPA and fine-tuned JEPA for each seed and LR. Requires a separate validation dataset.')}
    </label>}
    {!policy && !graph && <p>{current} · {l('Добавьте выборку для валидации, чтобы сравнить итоговый loss.','Add validation data to compare final loss.')}</p>}
    {policy && <p className="text-muted-foreground">{l('У каждого запуска свои веса. Данные и базовая модель общие. Для дополнительных методов студия подставит их настройки KL и клиппинга.','Each run starts from the same model and data and saves separate weights. Additional methods use their own KL and clipping defaults.')}</p>}
    <div className="flex flex-wrap gap-2">{methods.filter(m=>m.mode===mode).map(m=>
      <label key={m.id} className="flex gap-2 items-center rounded border border-border px-2 py-1">
        <input type="checkbox" checked={m.id===current||extra.includes(m.id)} disabled={m.id===current} onChange={()=>setExtra(toggle(extra,m.id))}/>{m.label}
      </label>)}</div>
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      <Field label="Learning rate · 1e-5, 2e-5" value={rates??lr} onChange={setRates}/>
      <Field label="Seed · 42, 43" value={seeds??seed} onChange={setSeeds}/>
      {!compareVision && !paired && !textGraph && <Field label={l('Случайная выборка · пусто для всех','Random subset · blank for all')} type="number" min={1} max={32} value={subset} onChange={setSubset}/>}
      {(kind!=='vlm'||!policy) && <Choice label={l('Устройство','Device')} value={resource} onChange={setResource} options={['cuda','cpu'].map(value=>({value,label:value.toUpperCase()}))}/>}
      <Field label={l('Минимум свободной памяти','Minimum free memory')+' · '+(resource==='cuda'?'VRAM':'RAM')+' GiB'} type="number" value={memory} onChange={setMemory}/>
    </div>
    {kind==='llm' && <label className="flex items-center gap-2"><input type="checkbox" checked={evaluate} onChange={()=>setEvaluate(!evaluate)}/>{l('Запустить бенчмарки после каждого обучения','Benchmark after each training run')}</label>}
    {evaluate && <div className="space-y-3 rounded bg-muted p-3">
      <p>{l('Нужны полные веса или объединённая LoRA. Задачи могут скачивать данные. Пустой лимит запускает весь набор.','Requires full weights or merged LoRA. Tasks may download data. Blank limit runs the full suite.')}</p>
      <div className="grid gap-3 sm:grid-cols-3">
        {textGraph?<p>{l('Итоговые веса','Final weights')} · {l('Контекст','Context')} {context}</p>:<Choice label={l('Веса','Weights')} value={snapshot} onChange={setSnapshot} options={[{value:'final',label:'Final'},{value:'best',label:'Best'}]}/>}
        <Field label={l('Лимит на задачу','Limit per task')} type="number" min={1} value={limit} onChange={setLimit}/>
        <Field label={l('Найти задачу','Search tasks')} value={search} onChange={setSearch}/>
      </div>
      {catalog.isLoading && <p>{l('Загружаю каталог…','Loading catalog…')}</p>}
      {catalog.error && <p role="alert">{catalog.error.message}</p>}
      {catalog.data && !catalog.data.runtime.ready && <p role="alert">{catalog.data.runtime.detail}</p>}
      <div className="max-h-44 overflow-auto grid sm:grid-cols-2 gap-2">{choices?.map(t=>
        <label key={t.id} className="flex items-center gap-2"><input type="checkbox" checked={tasks.includes(t.id)} onChange={()=>setTasks(toggle(tasks,t.id))}/>{t.name}</label>)}</div>
      <p className="text-xs">{tasks.join(' · ')}</p>
    </div>}
    <p className="text-xs text-muted-foreground">{l('До 32 запусков. Очередь выполняет их по одному. Если очередь включена, задания могут стартовать сразу.','Up to 32 runs, one at a time. Jobs may start immediately if the queue is enabled.')}</p>
    {send.error && send.variables?.body===body && <p role="alert" className="text-destructive">{send.error.message}</p>}
    {ready && <div className="max-h-52 overflow-auto rounded border border-border p-3 font-mono text-xs">
      {ready.variants.map(v=><div key={[v.algorithm,v.learning_rate,v.seed].join('/')}>{v.algorithm}{v.blocks!=null&&<> · {v.blocks} {l('бл.','blocks')} · h={v.hidden_size}</>} · LR {v.learning_rate} · seed {v.seed}{v.kl!=null && <> · KL {v.kl} · clip {v.clip_low}/{v.clip_high}</>}</div>)}
    </div>}
    {ready && ready.series_id ? <div className="flex flex-wrap gap-4"><Link className="underline" to="/jobs">{l('Серия добавлена. Открыть очередь и результаты','Series added. Open queue and results')}</Link>
        {graph&&<Link className="underline" to={'/experiments?series='+ready.series_id}>{l('Сравнить в Experiments','Compare in Experiments')}</Link>}</div> :
      <Button disabled={send.isPending||blocked} onClick={()=>send.mutate({body,preview:!ready})}>{ready?l('Добавить в очередь','Add to queue')+' · '+ready.jobs:l('Проверить серию','Preview series')}</Button>}
  </div>
}
