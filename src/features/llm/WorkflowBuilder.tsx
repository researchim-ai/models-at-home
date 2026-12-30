import {useState} from 'react'
import {useMutation,useQuery,useQueryClient} from '@tanstack/react-query'
import {Check,Database,FlaskConical,Layers3,Play,RefreshCw,RotateCcw,Square} from 'lucide-react'
import {api} from '@/api/client'
import {useDatasets,useGpuInfo,useModels,useTrainedModels} from '@/api/hooks'
import {WorkflowLibrary} from './WorkflowLibrary'
import {BenchmarkFields,BenchmarkResults} from './WorkflowBenchmarks'
import type {Workflow,Run,Stage,Draft} from '@/api/endpoints/workflows'
import {saveBlob,useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'
import {PipelineDownload} from '@/features/training/PipelineDownload'
import {PolicyInspector} from '@/features/training/PolicyInspector'
import {RewardSelect} from '@/features/training/RewardSelect'
import {Source,useReasons} from './QuickStart'
import {isDiffusionModel} from './modelKind'
import './workflow.css'

export const initialWorkflow:Workflow={
  modality:'llm',backend:'transformers',model_path:'',dataset_path:'',generator:'multiplication',examples:64,seed:42,gpu:null,sft_steps:5,policy_steps:5,holdout:8,
  algorithm:'grpo',reward:'exact_match',sft_lr:.0002,policy_lr:.00001,
}
export const initialVisionWorkflow:Workflow={
  ...initialWorkflow,modality:'vlm',generator:'counting',examples:24,holdout:4,sft_lr:.00002,
}
type Props={
  draft:Workflow
  edit:(value:Workflow)=>void
  selected:string
  select:(id:string)=>void
  monitor?:(id:string)=>void
}
function useLabels(algorithm:string):Record<Stage,string> {
  const c=useCopy()
  return {benchmark:c('Бенчмарки','Benchmarks'),data:c('Данные','Data'),sft:algorithm==='action'?'BC':'SFT',grpo:algorithm==='action'?'GRPO':algorithm.toUpperCase(),evaluate:c('Сравнение','Comparison')}
}
export function NumberField({label,value,min=1,max=500,change,step=1}:{
  label:string;value:number;min?:number;max?:number;change:(n:number)=>void;step?:number
}) {
  return <label className="wf-field">{label}
    <input type="number" min={min} max={max} step={step} value={Number.isNaN(value)?'':value}
      onChange={event=>change(event.currentTarget.valueAsNumber)}/>
  </label>
}
export function Timeline({steps,algorithm,run}:{steps:Stage[];algorithm:string;run?:Run<Draft>}){
  const labels=useLabels(algorithm)
  return <ol className="wf-timeline">{steps.map((key,i)=>{
    const done=run?.metrics.completed[key]
    return <li key={key} aria-current={run?.running && key===run.stage?'step':undefined} className={done?'done':''}>
      <span>{done?<Check size={14}/>:i+1}</span>{labels[key]}
    </li>
  })}</ol>
}

function Editor({draft:d,edit,select}:Props) {
  const c=useCopy()
  const vision=d.modality==='vlm'
  const reasons=useReasons()
  if(vision){
    reasons.architecture=c('Выберите VLM с визуальным энкодером и полными весами в формате safetensors.','Select a VLM with a vision encoder and full safetensors weights.')
    reasons.processor=c('В папке VLM нет конфигурации процессора изображений. Проверьте загрузку модели.','The VLM image processor configuration is missing. Check the model download.')
  }
  const [custom,setCustom]=useState(!!d.dataset_path)
  const local=useModels()
  const trained=useTrainedModels()
  const devices=useGpuInfo()
  const files=useDatasets()
  const models=[...(local.data?.models??[]),...(trained.data?.models??[])]
    .filter((m,i,items)=>m.type!=='lora' && !isDiffusionModel(m) && !m.path.toLowerCase().endsWith('.gguf') && items.findIndex(x=>x.path===m.path)===i)
  const datasets=files.data?.datasets.filter(f=>f.path.toLowerCase().endsWith('.jsonl'))??[]
  const objectives=useQuery({queryKey:['training','objectives'],queryFn:api.trainingObjectives,staleTime:60000})
  const choices=objectives.data?.filter(o=>o.mode==='rollout')??[]
  const policy=choices.find(o=>o.id===d.algorithm)
  const benchmarkReady=!d.benchmark || (d.benchmark.tasks.length>0 && Number.isInteger(d.benchmark.limit) && d.benchmark.limit>=1 && d.benchmark.limit<=500)
  const ready=benchmarkReady && [d.examples,d.seed,d.holdout,d.sft_steps,d.policy_steps,d.sft_lr,d.policy_lr].every(Number.isFinite)
    && !!d.model_path.trim() && (!custom || !!d.dataset_path.trim()) && !!(d.sft_steps || d.policy_steps)
  const query=useQuery({
    queryKey:['workflow-plan',d],enabled:ready,retry:false,refetchOnWindowFocus:false,
    queryFn:async({signal})=>{
      await new Promise(resolve=>setTimeout(resolve,300))
      signal.throwIfAborted()
      return api.workflowPlan(d,signal)
    },
  })
  const plan=ready && !query.isFetching && !query.error && query.data && 'id' in query.data?query.data:undefined
  const start=useMutation({mutationFn:api.workflowStart,onSuccess:job=>select(job.id)})
  const update=(patch:Partial<Workflow>)=>{start.reset();edit({...d,...patch})}
  const steps:Stage[]=['data']
  if(d.sft_steps) steps.push('sft')
  if(d.policy_steps) steps.push('grpo')
  if(d.holdout) steps.push('evaluate')
  if(d.benchmark) steps.push('benchmark')
  const policyEnabled=d.policy_steps!==0
  return <>
    <Timeline steps={steps} algorithm={d.algorithm}/>
    <div className="qs-grid">
      <section>
        <h2><Database size={17}/>{c('Модель и данные','Model and data')}</h2>
        <Source model label={c('Локальная модель','Local model')} items={models} path={d.model_path} change={model_path=>update({model_path})}/>
        <div className="qs-row">
          <select aria-label={c('Источник заданий','Task source')} value={custom?'file':d.generator} onChange={e=>{
            setCustom(e.target.value==='file');update({dataset_path:'',generator:e.target.value==='file'?(vision?'colors':'multiplication'):e.target.value})
          }}>
            {vision?<optgroup label="VLM">
              <option value="counting">{c('Подсчёт красных кругов','Count red circles')}</option>
              <option value="colors">{c('Цвет квадрата','Square color')}</option>
            </optgroup>:<>
            <option value="multiplication">{c('Сгенерировать задачи на умножение','Generate multiplication problems')}</option>
            <optgroup label="Reasoning Gym">
              <option value="gcd">{c('Наибольший общий делитель','Greatest common divisor')}</option>
              <option value="lcm">{c('Наименьшее общее кратное','Least common multiple')}</option>
              <option value="chain_sum">{c('Цепочки сумм','Chain sums')}</option>
              <option value="leg_counting">{c('Подсчёт ног животных','Leg counting')}</option>
              <option value="letter_counting">{c('Подсчёт букв','Letter counting')}</option>
              <option value="basic_arithmetic">{c('Арифметика','Basic arithmetic')}</option>
            </optgroup></>}
            <option value="file">{c('JSONL из библиотеки или с диска','Library or local JSONL')}</option>
          </select>
          {!custom && <NumberField label={c('Задачи','Examples')} value={d.examples} min={4} max={4096} change={examples=>update({examples})}/>}
        </div>
        {custom && <>
          <Source label={c('Датасет','Dataset')} items={datasets} path={d.dataset_path} change={dataset_path=>update({dataset_path})}/>
          <small>{vision?c('В каждой строке JSONL укажите image, question и answer. Путь к изображению задайте относительно папки с JSONL.','Use image, question and answer in each JSONL row. Image paths are relative to the dataset folder.'):c('До 16 МиБ. Одна пара prompt/answer, prompt/reference, instruction/output или user/assistant в messages на строку.','Up to 16 MiB. One prompt/answer, prompt/reference, instruction/output or user/assistant messages pair per line.')}</small>
        </>}
        <div className="wf-fields">
          <NumberField label="Seed" min={0} max={4294967295} value={d.seed} change={seed=>update({seed})}/>
          <NumberField label={vision?c('Тестовых изображений','Held-out images'):c('Для сравнения','Held out')} min={0} max={128} value={d.holdout} change={holdout=>update({holdout})}/>
        </div>
        <small>{vision?c('Все вопросы об одном изображении останутся в одной выборке. Укажите 0, чтобы пропустить сравнение.','Questions about the same image stay together. Set to zero to skip comparison.'):c('Удалим дубликаты и отложим вопросы до обучения. Ноль отключает сравнение.','Remove duplicates and reserve questions before training. Set to zero to skip comparison.')}</small>
        <hr/>
        <h2><Layers3 size={17}/>{c('Обучение','Training')}</h2>
        <label className="wf-field">{c('Движок обучения','Training backend')}
          <select value={d.backend} onChange={e=>update({backend:e.target.value as Workflow['backend']})}>
            <option value="transformers">Transformers</option>
            <option value="unsloth">Unsloth</option>
          </select>
        </label>
        {vision && <small>{c('Адаптер меняет языковую часть. Визуальный энкодер и проектор заморожены.','The adapter trains the language component. The vision encoder and projector stay frozen.')}</small>}
        {d.sft_steps>0 && <small>{!vision && d.backend==='unsloth'
          ?c('Unsloth считает ошибку SFT по всему диалогу, включая вопрос.','Unsloth computes SFT loss over the whole conversation, including the question.')
          :c('В SFT ошибку считаем только по ответам модели.','SFT loss covers assistant responses only.')}</small>}
        <label><input type="checkbox" checked={d.sft_steps!==0} onChange={e=>update({sft_steps:e.target.checked?5:0})}/> SFT · {c('Эталонные ответы','Reference answers')}</label>
        {d.sft_steps!==0 && <div className="wf-fields">
          <NumberField label={c('Шаги SFT','SFT steps')} value={d.sft_steps} change={sft_steps=>update({sft_steps})}/>
          <NumberField label="Learning rate · SFT" min={1e-8} max={.01} step={.00001} value={d.sft_lr} change={sft_lr=>update({sft_lr})}/>
        </div>}
        <label><input type="checkbox" checked={policyEnabled} onChange={e=>update({policy_steps:e.target.checked?5:0})}/> {c('Посттренинг по наградам','Reward-based post-training')}</label>
        {policyEnabled && <>
          <select aria-label={c('Алгоритм','Objective')} value={d.algorithm} onChange={e=>update({algorithm:e.target.value})}>
            {!policy && <option value={d.algorithm}>{d.algorithm.toUpperCase()}</option>}
            {choices.map(o=><option key={o.id} value={o.id}>{o.label}</option>)}
          </select>
          {policy && <small>{c(policy.description_ru,policy.description)}</small>}
          <div className="wf-fields">
            <NumberField label={c('Шаги политики','Policy steps')} value={d.policy_steps} change={policy_steps=>update({policy_steps})}/>
            <NumberField label={c('Learning rate · политика','Learning rate · policy')} min={1e-8} max={.01} step={.000001} value={d.policy_lr} change={policy_lr=>update({policy_lr})}/>
          </div>
          <div className="wf-rewards">
            <RewardSelect kind={d.modality} value={d.reward} secondary={d.secondary??undefined} recipe={d.recipe??undefined}
              onChange={(reward,secondary,recipe)=>update({reward,secondary,recipe})}/>
          </div>
        </>}
        {!vision && <BenchmarkFields value={d.benchmark} change={benchmark=>update({benchmark})}/>}
      </section>
      <section className="qs-plan">
        <div className="qs-row justify-between">
          <h2><FlaskConical size={17}/>{c('План запуска','Run plan')}</h2>
          <Button size="sm" variant="ghost" disabled={!ready || query.isFetching} onClick={()=>{start.reset();void query.refetch()}}>
            <RefreshCw size={14} className={query.isFetching?'animate-spin':''}/>{c('Проверить','Recheck')}</Button>
        </div>
        <select aria-label="GPU" value={d.gpu??''} onChange={e=>update({gpu:e.target.value===''?null:Number(e.target.value)})}>
          <option value="">{c('Авто · максимум свободной VRAM','Auto · most free VRAM')}</option>
          {devices.data?.gpus.map(g=><option key={g.id} value={g.id}>GPU {g.id} · {(g.memory_total_gb-g.memory_used_gb).toFixed(1)} GiB</option>)}
        </select>
        {!ready && benchmarkReady && <p className="qs-empty">{c('Выберите модель, источник данных и хотя бы один этап обучения. Нужна видеокарта NVIDIA.','Select a model, data and at least one training stage. Requires an NVIDIA GPU.')}</p>}
        {ready && query.isFetching && <small role="status">{c('Проверяем данные и ресурсы…','Checking data and resources…')}</small>}
        {ready && query.error && <p role="alert">{query.error.message}</p>}
        {ready && query.data && 'issue' in query.data && <p role="alert">{reasons[query.data.issue]??query.data.issue}</p>}
        {plan && <>
          <div className="wf-counts">
            <span><b>{plan.data.train}</b>{c('Обучение','Train')}</span>
            <span><b>{plan.data.test}</b>{c('Проверка','Test')}</span>
            <span><b>{plan.data.removed}</b>{c('Повторы','Duplicates')}</span>
          </div>
          <div className="qs-preview">
            {plan.data.image && <img className="wf-thumbnail" src={plan.data.image} alt={c('Обучающий пример','Training example')}/>}
            <p>{plan.data.prompt}</p><b>{plan.data.answer}</b></div>
          <dl>
            <div><dt>GPU {plan.gpu.id}</dt><dd>{plan.gpu.name}</dd></div>
            <div><dt>{c('Оценка VRAM / свободно','VRAM estimate / free')}</dt><dd>{plan.memory} / {plan.gpu.free} GiB</dd></div>
            <div><dt>{c('Резерв на диске','Disk budget')}</dt><dd>{plan.disk} GiB</dd></div>
            <div><dt>{c('Адаптер','Adapter')}</dt><dd>{plan.method==='qlora'?'QLoRA':'LoRA'} · r8</dd></div>
          </dl>
          {d.sft_steps>0 && policyEnabled && <small>{c('Политика продолжит обучение адаптера SFT с новым оптимизатором.','Policy training starts from the SFT adapter with a new optimizer.')}</small>}
          {d.holdout>0 && <small>{c('Проверим каждую версию на одних и тех же вопросах. Считаем полное совпадение с эталоном при генерации до 64 токенов.','Every model gets the same held-out questions. Score exact matches with up to 64 generated tokens.')}</small>}
        </>}
        <Button disabled={!plan||start.isPending} onClick={()=>plan && start.mutate({...d,id:plan.id})}><Play size={15}/>{c('Запустить пайплайн','Run pipeline')}</Button>
        {start.error && <p role="alert">{start.error.message}</p>}
        {plan && <div className="wf-download"><PipelineDownload kind="workflow" generated={!custom} config={{request:d,id:plan.id}} disabled={start.isPending}/></div>}
      </section>
    </div>
  </>
}
function StageMetrics({id,live,policy}:{id:string;live:boolean;policy:boolean}){
  const c=useCopy()
  const query=useQuery({queryKey:['workflow-metrics',id],queryFn:()=>api.runMetrics(id),refetchInterval:live?2000:false})
  const m=query.data?.metrics
  if(query.error) return <p role="alert">{query.error.message}</p>
  if(!m) return <small role="status">{c('Загружаем…','Loading…')}</small>
  return <div className="wf-stage-metrics">
    <small>{id} · {m.status} · {c('Шаг','Step')} {m.step} · Loss {m.loss?.toFixed(5)??'—'}</small>
    {m.error && <p role="alert">{m.error}</p>}
    {policy && <PolicyInspector runId={id} live={live}/>}
  </div>
}

function Results({selected,select,edit,monitor}:Props) {
  const c=useCopy()
  const query=useQuery({queryKey:['workflow',selected],queryFn:()=>api.workflowRun(selected),refetchInterval:q=>q.state.data?.running?1200:false})
  const run=query.data
  const labels=useLabels(run?.request.algorithm??'grpo')
  const [inspected,inspect]=useState('')
  const [filter,setFilter]=useState<'all'|'errors'|'lost'|'fixed'>('all')
  const repeat=useMutation({mutationFn:(stage:Stage)=>api.workflowRepeat(selected,stage),onSuccess:job=>select(job.id)})
  const stop=useMutation({mutationFn:()=>api.workflowStop(selected),onSuccess:()=>query.refetch()})
  if(query.error) return <p role="alert">{query.error.message}</p>
  if(!run) return <p role="status">{c('Загружаем…','Loading…')}</p>
  const {metrics,summary,comparison}=run
  const names:Record<string,string>={...labels,base:c('Базовая','Base')}
  const statuses:Record<string,string>={initializing:c('Подготовка','Preparing'),running:c('Выполняется','Running'),completed:c('Завершён','Completed'),error:c('Ошибка','Failed'),stopped:c('Остановлен','Stopped')}
  const keys=['base',...summary.stages].filter(k=>comparison?.scores[k]!=null)
  const finalStage=keys[keys.length-1]
  const all=comparison?.rows??[]
  const lost=all.filter(row=>row.predictions.base.correct && !row.predictions[finalStage].correct)
  const fixed=all.filter(row=>!row.predictions.base.correct && row.predictions[finalStage].correct)
  const errors=all.filter(row=>keys.some(k=>!row.predictions[k].correct))
  const rows={all,errors,lost,fixed}[filter]
  return <>
    <Timeline steps={summary.stages} algorithm={run.request.algorithm} run={run}/>
    <div className="qs-grid">
      <section>
        <div className="qs-row justify-between"><h2>{run.model} · {statuses[run.status]}</h2>
          {run.running && !['completed','error','stopped'].includes(run.status) && <Button variant="outline" disabled={stop.isPending} onClick={()=>stop.mutate()}><Square size={13}/>{c('Остановить','Stop')}</Button>}
        </div>
        <small>{new Date(run.created).toLocaleString(c('ru-RU','en-US'))} · GPU {summary.gpu.id} · {summary.data.train} {c('обучающих примеров','training examples')}</small>
        {summary.stages.map((key,i)=>{
          const current=metrics.completed[key]??(run.stage===key?metrics.current:undefined)
          const runId=current?.run_id
          const available=summary.stages.slice(0,i).every(k=>k==='data'||metrics.completed[k])
          return <div key={key} className="wf-step">
            <div className="qs-row"><b>{labels[key]}</b>
              {metrics.completed[key] && <Check size={16}/>}
              {current?.task && <small>{current.task} · {current.requests} {c('запросов','requests')}</small>}
              {current?.model && <small>{names[current.model]}</small>}
              {current?.total && <small>{current.step} / {current.total}</small>}
              {current?.loss!=null && <small>loss {current.loss.toFixed(5)}</small>}
              {runId && <Button variant="ghost" size="sm" aria-expanded={monitor?undefined:inspected===runId} onClick={()=>monitor?monitor(runId):inspect(inspected===runId?'':runId)}>{c('Метрики','Metrics')}</Button>}
              {current?.model_id && <a className="text-sm underline" href={'#/benchmarking?model='+current.model_id}>{c('Бенчмарки','Benchmarks')}</a>}
              {!run.running && available && <Button className="ml-auto" size="sm" variant="outline" disabled={repeat.isPending} onClick={()=>repeat.mutate(key)}>
                <RotateCcw size={13}/>{c('Начать отсюда','Run from here')}</Button>}
            </div>
            {current?.total && <progress className="w-full" value={current.step??0} max={current.total}/>}
            {current?.groups!=null && current.groups>0 && <>
              <small>{c('Группы с одинаковой наградой','Uniform reward groups')} {current.uniform??0} / {current.groups}
                {current.reward!=null && ' · Reward '+current.reward.toFixed(3)}
                {current.max_grad_norm!=null && ' · max ‖∇‖ '+current.max_grad_norm.toPrecision(3)}</small>
              {metrics.completed[key] && current.max_grad_norm===0 && current.uniform===current.groups &&
                <p role="alert">{c('В каждой группе ответы получили одинаковые награды. Градиент был нулевым. Проверьте функцию награды или измените сложность заданий.','Every group had identical rewards and gradients were zero. Check the reward function or change task difficulty.')}</p>}
            </>}
            {runId && inspected===runId && <StageMetrics id={runId} live={run.running && !metrics.completed[key]} policy={key==='grpo'}/>}
            {current?.adapter && <small className="select-all">{current.adapter}</small>}
          </div>
        })}
        {!run.running && <small>{c('Повтор создаёт новый запуск. Веса предыдущих этапов проверяются и используются снова.','Repeating creates a new run and reuses verified weights from earlier stages.')}</small>}
        {(metrics.error||stop.error||repeat.error) && <p role="alert">{repeat.error?.message||stop.error?.message||metrics.error}</p>}
      </section>
      <section>
        <h2>{c('Настройки запуска','Run settings')}</h2>
        <small>{run.request.backend==='unsloth'?'Unsloth':'Transformers'} · {run.request.dataset_path||(run.request.generator==='counting'?c('Подсчёт кругов','Count circles'):run.request.generator==='colors'?c('Цвет квадрата','Square color'):run.request.generator==='multiplication'?c('Встроенный генератор','Built-in generator'):'Reasoning Gym · '+run.request.generator)} · Seed {run.request.seed}</small>
        <Button type="button" variant="outline" onClick={()=>{edit({...initialWorkflow,...run.request});select('')}}>{c('Изменить копию','Edit a copy')}</Button>
        <div className="wf-download"><PipelineDownload kind="workflow" generated={!run.request.dataset_path} config={{request:run.request,id:summary.id}} disabled={run.running}/></div>
        {comparison && <>
          <hr/><h2>Exact Match · {comparison.rows.length}</h2>
          <div className="wf-counts">{keys.map(k=><span key={k}><b>{(100*comparison.scores[k]).toFixed(1)}%</b>{names[k]}</span>)}</div>
          <Button variant="outline" onClick={()=>saveBlob(new Blob([JSON.stringify(comparison,null,2)],{type:'application/json'}),'comparison-'+selected+'.json')}>{c('Скачать ответы и оценки','Download answers and scores')}</Button>
        </>}
      </section>
    </div>
    {(run.benchmark || run.stage==='benchmark') && <BenchmarkResults run={run}/>}
    {comparison && <div className="wf-report">
      <div className="qs-row justify-between"><h2>{c('Ответы моделей','Model responses')} · {rows.length}</h2>
        <div className="quick-modes wf-filters" role="group" aria-label={c('Фильтр ответов','Filter responses')}>
          <button type="button" aria-pressed={filter==='all'} onClick={()=>setFilter('all')}>{c('Все','All')}</button>
          <button type="button" aria-pressed={filter==='errors'} onClick={()=>setFilter('errors')}>{c('Только с ошибками','Errors only')}</button>
          <button type="button" aria-pressed={filter==='fixed'} onClick={()=>setFilter('fixed')}>{c('Исправлено','Fixed')} · {fixed.length}</button>
          <button type="button" aria-pressed={filter==='lost'} onClick={()=>setFilter('lost')}>{c('Новые ошибки','New errors')} · {lost.length}</button>
        </div>
      </div>
      <small>{c('Исправления и новые ошибки сравниваем с базовой моделью после последнего этапа','Fixes and new errors compare the last stage against the base model')} · {names[finalStage]}</small>
      {!rows.length && <p className="qs-empty">{c('Нет ответов с таким результатом.','No responses match this filter.')}</p>}
      {rows.map((row,i)=><details key={JSON.stringify([row.image,row.prompt])} open={i===0}>
        <summary>{row.thumbnail && <img className="wf-thumbnail" src={row.thumbnail} alt={c('Тестовый пример','Test example')}/>}{row.prompt}</summary>
        <small>{c('Эталон','Reference')} · {row.answer}</small>
        {keys.map(k=><div key={k} className="wf-answer"><b>{names[k]}</b><span>{row.predictions[k].answer||'∅'}</span>
          <strong className={row.predictions[k].correct?'':'text-destructive'}>{row.predictions[k].correct?c('Верно','Correct'):c('Ошибка','Miss')}</strong></div>)}
      </details>)}
    </div>}
  </>
}

export function WorkflowBuilder(props:Props){
  return <WorkflowFrame {...props}>
    {select=>props.selected?<Results key={props.selected} {...props} select={select}/>:<Editor {...props} select={select}/>}
  </WorkflowFrame>
}

export function WorkflowFrame<T extends Draft>(props:{draft:T;edit:(d:T)=>void;select:(id:string)=>void;selected:string;children:(select:(id:string)=>void)=>React.ReactNode}){
  const [revision,setRevision]=useState(0)
  const c=useCopy()
  const cache=useQueryClient()
  const history=useQuery({queryKey:['workflow-history'],queryFn:api.workflowRuns,refetchInterval:10000})
  const select=(key:string)=>{
    props.select(key)
    void cache.invalidateQueries({queryKey:['workflow-history']})
  }
  return <div className="quick-start wf">
    <div className="qs-row justify-between">
      <h2>{c('Пайплайн обучения','Training pipeline')}</h2>
      <select aria-label={c('История пайплайнов','Pipeline history')} value={props.selected} onChange={e=>select(e.target.value)}>
        <option value="">{c('Конструктор','Builder')}</option>
        {props.selected && !history.data?.some(r=>r.id===props.selected) && <option value={props.selected}>{props.selected.slice(0,8)}</option>}
        {history.data?.filter(r=>(r.modality??'llm')===props.draft.modality).map(r=><option key={r.id} value={r.id}>{new Date(r.created).toLocaleString(c('ru-RU','en-US'))} · {r.model}</option>)}
      </select>
      {props.selected && <Button variant="outline" onClick={()=>select('')}>{c('В конструктор','Builder')}</Button>}
    </div>
    {history.error && <p role="alert">{history.error.message}</p>}
    {!props.selected && <WorkflowLibrary draft={props.draft} apply={value=>{
      if(value.modality===props.draft.modality){
        props.edit(value as T)
        setRevision(v=>v+1)
      }
    }}/>}
    <div key={revision}>{props.children(select)}</div>
  </div>
}
