import {useState} from 'react'
import {useQuery} from '@tanstack/react-query'
import {api} from '@/api/client'
import {useTrainingRuns} from '@/api/hooks'
import {saveBlob, useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'
import {Input} from '@/components/ui/input'
import {OnlineEnvironment, type PracticeMix} from '@/features/llm/OnlineEnvironment'
import {useTrainingStore} from '@/stores/trainingStore'
import {PolicyReport} from './PolicyEvaluation'
import {PolicyInspector} from './PolicyInspector'

const panel = 'space-y-4 rounded-xl border border-border bg-card p-5 text-sm min-w-0'
const select = 'rounded-md border bg-background px-2 py-2 text-sm min-w-0 max-w-full'

export function EpisodePlayer() {
  const l = useCopy()
  const [scenario,choose] = useState('warehouse')
  const [seed,setSeed] = useState('42')
  const [actions,setActions] = useState<string[]>([])
  const [input,type] = useState('')
  const catalog = useQuery({queryKey:['online-scenarios'],queryFn:api.onlineScenarios})
  const valid = /^\d+$/.test(seed) && +seed <= 2147483647
  const episode = useQuery({
    queryKey:['episode',scenario,seed,actions],
    queryFn:()=>api.playEpisode(scenario,+seed,actions),
    enabled:valid, retry:false, staleTime:Infinity, gcTime:60_000,
  })
  const data = episode.data
  function reset() { setActions([]); type('') }
  return <section className={panel}>
    <h3 className="font-semibold">{l('Пройти задачу вручную','Try an episode')}</h3>
    <div className="flex flex-wrap gap-3 items-end">
      <select className={select} aria-label={l('Среда','Environment')} value={scenario}
        onChange={e=>{choose(e.target.value);reset()}}>
        {catalog.data?.map(s=><option key={s.id} value={s.id}>{s.name}</option>)}
      </select>
      <label className="text-xs">Seed<Input className="w-28" value={seed} inputMode="numeric"
        onChange={e=>{setSeed(e.target.value);reset()}}/></label>
      <Button variant="outline" onClick={reset}>{l('Сначала','Restart')}</Button>
    </div>
    {!valid ? <p role="alert">0 – 2147483647</p> : episode.error || catalog.error ?
      <p role="alert">{episode.error?.message ?? catalog.error?.message}</p> :
      !data ? <p role="status">{l('Готовим задачу…','Preparing task…')}</p> : <>
      <div className="rounded-lg bg-muted/60 p-3 space-y-2 break-words">
        <p>{data.prompt}</p>
        {data.initial && <strong className="block">{data.initial}</strong>}
        {data.steps.map((s,i)=><div key={i} className="border-t pt-2">
          <code>{s.ok?'✓':'×'} {s.action}</code>
          {s.observation && <p className="mt-1">{s.observation}</p>}
        </div>)}
      </div>
      <p className="text-xs text-muted-foreground">{data.tools.join(' · ')} · {actions.length} / {data.turns} {l('ходов, включая ответ','turns including final answer')}</p>
      {data.done ? <p role="status" className="font-medium">{data.passed ?
        l('Задача решена · награда 1','Solved · reward 1') :
        l('Награда 0. Проверьте порядок команд, лимит ходов и ответ.','Reward 0. Check the command order, turn limit and answer.')}</p> :
        <form className="flex gap-2" onSubmit={e=>{
          e.preventDefault()
          if(input.trim()) { setActions([...actions,input.trim()]); type('') }
        }}>
          <Input maxLength={128} value={input} onChange={e=>type(e.target.value)}
            aria-label={l('Команда или ответ','Command or answer')} placeholder={l('Команда или ответ','Command or answer')}/>
          <Button disabled={!input.trim()}>{l('Ход','Send')}</Button>
        </form>}
    </>}
    {actions.length>0 && <Button variant="outline" onClick={()=>{type(actions.at(-1)!);setActions(actions.slice(0,-1))}}>
      {l('Отменить ход','Undo turn')}</Button>}
    <p className="text-xs text-muted-foreground">{l(
      'Здесь работают те же команды и проверка Exact Match, что в тренировке. Другой текст считается финальным ответом.',
      'Uses the same commands and Exact Match check as training. Other text counts as your final answer.'
    )}</p>
  </section>
}

function AgentHistory({suggest}:{suggest?:(mix:PracticeMix)=>void}) {
  const l = useCopy()
  const {data,error} = useTrainingRuns()
  const catalog = useQuery({queryKey:['online-scenarios'],queryFn:api.onlineScenarios})
  const runs = (data?.runs ?? []).filter(r=>['grpo','vlm_grpo'].includes(r.stage) && (r.config?.policy_turns??1)>1)
    .sort((a,b)=>(b.started_at??'').localeCompare(a.started_at??''))
  const [picked,pick] = useState('')
  const run = runs.find(r=>r.run_id===picked) ?? runs[0]
  const id = run?.run_id
  const live = !!run?.process_running || run?.status==='running'
  const metrics = useQuery({queryKey:['agent-metrics',id],queryFn:()=>api.runMetrics(id),enabled:!!id,refetchInterval:live?5000:false})
  const stats = metrics.data?.metrics?.policy_stats?.curriculum
  const seed = Object.values(stats ?? {})[0]?.split?.seed
  const counts:PracticeMix['counts'] = {}
  for(const s of catalog.data ?? []) {
    const row = stats?.[s.name]
    if(row?.responses && row.split && row.split.seed === seed) {
      counts[s.id] = {count:32 + Math.round(224*(1-row.passed/row.responses)),validation:row.split.validation}
    }
  }
  const complete = Object.keys(counts).length>=2 && Object.keys(counts).length===Object.keys(stats ?? {}).length
  return <section className={panel}>
    <h3 className="font-semibold">{l('Разбор траекторий','Trajectory explorer')}</h3>
    {(error || metrics.error) && <p role="alert">{error?.message ?? metrics.error?.message}</p>}
    {!id ? <p className="text-muted-foreground">{l('Здесь появятся запуски LLM и VLM с несколькими ходами.','Multi-turn LLM and VLM runs will appear here.')}</p> : <>
      <select className={select} value={id} onChange={e=>pick(e.target.value)} aria-label={l('Запуск','Run')}>
        {runs.map(r=><option key={r.run_id} value={r.run_id}>{r.experiment_name} · {r.stage} · {r.run_id}</option>)}
      </select>
      <PolicyInspector key={id} runId={id} live={live}/>
      <PolicyReport metrics={metrics.data?.metrics}/>
      {suggest && run.stage==='grpo' && seed!=null && complete && <>
        <p className="text-xs text-muted-foreground">{l(
          'Для следующего цикла можно взять по 32 задачи и добавить до 224 пропорционально доле ошибок на обучении. Проверьте состав и seed перед созданием.',
          'Start the next cycle with 32 tasks per category and add up to 224 in proportion to training errors. Review the mix and seed before creating files.'
        )}</p>
        <Button variant="outline" onClick={()=>suggest({seed,counts})}>{l('Заполнить по ошибкам','Suggest mix from errors')}</Button>
      </>}
    </>}
  </section>
}

function DistributedPlan() {
  const l = useCopy()
  const c = useTrainingStore(s=>s.config)
  const batch = (c.grpo_train_batch_size ?? 2)*(c.gradient_accumulation ?? 1)
  const groups = c.grpo_prompt_batch_size ?? 8
  const compatible = c.training_backend==='models-at-home' && c.tuning_method==='lora' &&
    c.optimizer==='adamw' && c.mixed_precision!=='fp16' && batch===groups*(c.grpo_group_size??8) &&
    !!(c.base_model_path || c.model_path) && !!(c.grpo_dataset_path || c.dataset_path)
  function download() {
    const plan = {...c, gpu_ids:[], policy_rollout_gpu:undefined,policy_rollout_mode:undefined,
      policy_patience:0,policy_token_budget:0,resume_from_checkpoint:undefined,
      grpo_max_prompts:Math.max(c.grpo_max_prompts??0,groups*(c.max_steps??0))}
    void saveBlob(new Blob([JSON.stringify(plan,null,2)],{type:'application/json'}),'agent-grpo.json')
  }
  return <details className="border-t pt-3 space-y-3 text-xs">
    <summary className="cursor-pointer font-medium">{l('Распределённое обучение · torchrun','Distributed training · torchrun')}</summary>
    <p>{l('По одной копии модели на GPU. Процессы получают разные задачи и объединяют градиенты перед каждым обновлением. Нужны одинаковые пути к весам и данным на всех машинах.',
      'One model replica per GPU. Workers sample different tasks and reduce gradients before each update. Use identical model and data paths on all machines.')}</p>
    <p>{l('Экспортируется отдельная конфигурация для запуска из терминала. Каждый процесс генерирует сам. Отключены ранняя остановка, лимит токенов и продолжение из checkpoint.',
      'Exports a separate terminal configuration. Each rank generates locally. Early stopping, token limits and checkpoint resume are disabled.')}</p>
    {!compatible && <p className="text-muted-foreground">{l('Выберите модель и данные, Models at Home, LoRA, AdamW, BF16 или FP32 и ровно один полный батч за шаг.',
      'Select a model and dataset, Models at Home, LoRA, AdamW, BF16 or FP32 and one full rollout batch per update.')}</p>}
    <Button size="sm" variant="outline" disabled={!compatible} onClick={download}>{l('Скачать план','Download plan')} · JSON</Button>
    <pre className="p-3 bg-muted rounded-md whitespace-pre-wrap break-all">torchrun --standalone --nproc-per-node=2 scripts/distributed-grpo.py --transport gloo --config agent-grpo.json --output runs/cluster-01</pre>
  </details>
}

export function AgentLab({onNavigate}:{onNavigate:(tab:string)=>void}) {
  const l = useCopy()
  const {config:c,updateConfig,setStage} = useTrainingStore()
  const [draft,setDraft] = useState<{version:number;mix?:PracticeMix}>({version:0})
  const ready = c.stage==='grpo' && c.grpo_algorithm==='grpo' && (c.parallel_mode??'single')==='single'
    && !(c.fp16_pure && c.mixed_precision==='fp16')
  function configure() {
    setStage('grpo')
    updateConfig({training_backend:'models-at-home',parallel_mode:'single',gpu_ids:c.gpu_ids?.slice(0,1),fp16_pure:false,tuning_method:'lora',
      optimizer:'adamw',use_lora:true,lora_r:8,lora_alpha:16,lora_dropout:0,grpo_group_size:4,grpo_train_batch_size:4,
      grpo_prompt_batch_size:1,gradient_accumulation:1,grpo_max_new_tokens:128,max_steps:100,eval_steps:20,
      policy_auto_scoring:true,policy_save_best:true,policy_patience:3,merge_lora:false})
  }
  return <div className="space-y-5 mt-5 max-w-7xl mx-auto">
    <section className={panel}>
      <h2 className="text-xl font-semibold">{l('Обучение агентов','Agent Training Lab')}</h2>
      <p>{l('Выберите языковую модель, проверьте команды среды и подключите задачи. Запуск и настройки общие с LLM. Для задач с изображениями выберите GRPO в разделе VLM.',
        'Choose a language model, try the commands and attach tasks. Launch and settings are shared with LLM. For image tasks select GRPO in VLM.')}</p>
      <div className="flex flex-wrap gap-3 items-center">
        <Button variant="outline" onClick={()=>onNavigate('models')}>{l('Выбрать модель','Choose model')}</Button>
        <span className="flex-1 break-all text-xs text-muted-foreground">{c.model_path || c.model_id || '—'}</span>
        {ready && <Button onClick={()=>onNavigate('launch')}>{l('К запуску','Review launch')}</Button>}
      </div>
      {ready && <DistributedPlan/>}
      {ready && !!c.policy_transfer_count && <div className="flex flex-wrap gap-3 items-center text-xs">
        <span>{l('Перенос навыка · задач до и после обучения','Skill transfer · cases before and after training')} · {3*c.policy_transfer_count}</span>
        <Button size="sm" variant="outline" onClick={()=>updateConfig({policy_transfer_count:undefined})}>
          {l('Отключить проверку переноса','Disable transfer test')}
        </Button>
      </div>}
      {ready && !!c.policy_round_steps && <div className="flex items-center flex-wrap gap-3 text-xs tabular-nums">
        <span>{l('Автоматическое обновление задач каждые','Automatic task refresh every')} {c.policy_round_steps} {l('шагов','steps')}</span>
        <Button size="sm" variant="outline" onClick={()=>updateConfig({policy_round_steps:undefined})}>
          {l('Отключить раунды','Disable rounds')}
        </Button>
      </div>}
      {!ready && <div className="border-t pt-3 space-y-2">
        <p className="text-xs">{l('Заменит настройки этапа LLM. Один GPU, 4 ответа на запрос, 100 шагов, проверка каждые 20 шагов с сохранением лучших весов.',
          'Replaces LLM stage settings. One GPU, 4 answers per prompt, 100 steps, validation every 20 steps with best weights saved.')}</p>
        <Button onClick={configure}>{l('Настроить GRPO и LoRA','Set up GRPO and LoRA')}</Button>
      </div>}
    </section>
    <div className="grid items-start gap-5 xl:grid-cols-2" id="agent-tasks">
      {ready && <OnlineEnvironment lab onSft={()=>onNavigate('launch')} key={draft.version} suggestion={draft.mix}/>}
      <EpisodePlayer/>
    </div>
    <AgentHistory suggest={ready ? mix=>{
      setDraft({version:draft.version+1,mix})
      document.getElementById('agent-tasks')?.scrollIntoView?.({block:'start'})
    }:undefined}/>
  </div>
}
