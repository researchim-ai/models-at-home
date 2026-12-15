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
  const [open,setOpen] = useState(false)
  const c = config as Record<string,unknown>
  const control = kind==='vla' && c.architecture==='native_vla' && c.action_horizon===1
  const current = String(control?(c.offline_method??'bc'):kind==='vla'||kind==='world'||c.architecture==='blueprint_vlm'?c.architecture:c.grpo_algorithm || 'grpo')
  return <details className="rounded-lg border border-border bg-card p-4" onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer text-sm font-semibold">{l('Серия экспериментов · сравнить настройки','Experiment series · compare settings')}</summary>
    {open && <Planner key={current+String(c.action_type)} kind={kind} config={c} current={current}/>}
  </details>
}

function Planner({kind,config,current}:{kind:string;config:Record<string,unknown>;current:string}) {
  const l = useCopy()
  const catalogMethods = usePolicies().data ?? []
  const policy = kind==='llm'||(kind==='vlm' && config.architecture!=='blueprint_vlm')
  const [compare,setCompare] = useState(false)
  const compareVision = !!config.vision_component && compare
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
  const lr = String((kind==='llm' && config.grpo_learning_rate) || config.learning_rate || (kind==='llm'?5e-4:2e-5))
  const seed = String(config.seed ?? 42)
  const body = JSON.stringify({kind,payload:config,name:config.experiment_name||kind.toUpperCase(),
    resource,...(compareVision?{compare_vision:true}:{}),memory_gib:Number(memory),algorithms:[current,...extra],seeds:numbers(seeds??seed),
    learning_rates:numbers(rates??lr),sample_size:subset&&!compareVision?Number(subset):null,
    tasks:evaluate?tasks:[],snapshot,limit:limit?Number(limit):null})
  const send = useMutation({mutationFn:({body,preview}:{body:string;preview:boolean})=>api.labSeries({...JSON.parse(body),preview})})
  const ready = send.variables?.body===body && send.data
  const toggle = (ids:string[],id:string) => ids.includes(id)?ids.filter(v=>v!==id):[...ids,id]
  const blocked = evaluate && (!tasks.length || !catalog.data?.runtime.ready)
  const choices = catalog.data?.tasks.filter(t=>[t.name,t.category,t.id].join(' ').toLowerCase().includes(search.toLowerCase()))
  return <div className="mt-4 space-y-4 text-sm">
    {!!config.vision_component && <label className="flex items-start gap-2 rounded border p-3">
      <input type="checkbox" checked={compare} onChange={event=>setCompare(event.target.checked)}/>
      {l('Сравнить три режима для каждого seed и LR — с нуля, заморозка JEPA и дообучение JEPA. Укажите отдельный набор для валидации.',
         'Compare scratch, frozen JEPA and fine-tuned JEPA for each seed and LR. Requires a separate validation dataset.')}
    </label>}
    {!policy && <p>{current} · {l('Добавьте выборку для валидации, чтобы сравнить итоговый loss.','Add validation data to compare final loss.')}</p>}
    {policy && <p className="text-muted-foreground">{l('У каждого запуска свои веса. Данные и базовая модель общие. Для дополнительных методов студия подставит их настройки KL и клиппинга.','Each run starts from the same model and data and saves separate weights. Additional methods use their own KL and clipping defaults.')}</p>}
    <div className="flex flex-wrap gap-2">{methods.filter(m=>m.mode===mode).map(m=>
      <label key={m.id} className="flex gap-2 items-center rounded border border-border px-2 py-1">
        <input type="checkbox" checked={m.id===current||extra.includes(m.id)} disabled={m.id===current} onChange={()=>setExtra(toggle(extra,m.id))}/>{m.label}
      </label>)}</div>
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      <Field label="Learning rate · 1e-5, 2e-5" value={rates??lr} onChange={setRates}/>
      <Field label="Seed · 42, 43" value={seeds??seed} onChange={setSeeds}/>
      {!compareVision && <Field label={l('Случайная выборка · пусто для всех','Random subset · blank for all')} type="number" min={1} max={32} value={subset} onChange={setSubset}/>}
      {(kind!=='vlm'||!policy) && <Choice label={l('Устройство','Device')} value={resource} onChange={setResource} options={['cuda','cpu'].map(value=>({value,label:value.toUpperCase()}))}/>}
      <Field label={l('Минимум свободной памяти','Minimum free memory')+' · '+(resource==='cuda'?'VRAM':'RAM')+' GiB'} type="number" value={memory} onChange={setMemory}/>
    </div>
    {kind==='llm' && <label className="flex items-center gap-2"><input type="checkbox" checked={evaluate} onChange={()=>setEvaluate(!evaluate)}/>{l('Запустить бенчмарки после каждого обучения','Benchmark after each training run')}</label>}
    {evaluate && <div className="space-y-3 rounded bg-muted p-3">
      <p>{l('Нужны полные веса или объединённая LoRA. Задачи могут скачивать данные. Пустой лимит запускает весь набор.','Requires full weights or merged LoRA. Tasks may download data. Blank limit runs the full suite.')}</p>
      <div className="grid gap-3 sm:grid-cols-3">
        <Choice label={l('Веса','Weights')} value={snapshot} onChange={setSnapshot} options={[{value:'final',label:'Final'},{value:'best',label:'Best'}]}/>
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
      {ready.variants.map(v=><div key={[v.algorithm,v.learning_rate,v.seed].join('/')}>{v.algorithm} · LR {v.learning_rate} · seed {v.seed}{v.kl!=null && <> · KL {v.kl} · clip {v.clip_low}/{v.clip_high}</>}</div>)}
    </div>}
    {ready && ready.series_id ? <Link className="underline" to="/jobs">{l('Серия добавлена. Открыть очередь и результаты','Series added. Open queue and results')}</Link> :
      <Button disabled={send.isPending||blocked} onClick={()=>send.mutate({body,preview:!ready})}>{ready?l('Добавить в очередь','Add to queue')+' · '+ready.jobs:l('Проверить серию','Preview series')}</Button>}
  </div>
}
