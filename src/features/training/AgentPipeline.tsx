import {useState} from 'react'
import {useMutation, useQuery} from '@tanstack/react-query'
import {api} from '@/api/client'
import {Field, useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'
import {useTrainingStore} from '@/stores/trainingStore'

type Props = {seed:number;mix:Array<{scenario:string;count:number;validation:number}>}
const tasks:Record<string,string> = {
  arc_easy:'ARC Easy', arc_challenge:'ARC Challenge', hellaswag:'HellaSwag',
  winogrande:'WinoGrande', gsm8k:'GSM8K',
}
const settings = {sft_steps:40, rounds:3, interval:8, transfer:3, limit:25, memory_gib:8}
const valid = (value:number, min:number, max:number) => Number.isInteger(value) && value>=min && value<=max

function StageProgress({id,total,live}:{id:string;total:number;live:boolean}) {
  const l = useCopy()
  const {data,error} = useQuery({queryKey:['agent-stage',id,live],queryFn:()=>api.runMetrics(id),refetchInterval:live?4000:false})
  const m = data?.metrics
  if (error) return <p role="alert">{error.message}</p>
  if (!m) return null
  const point = m.policy_stats?.history?.at(-1)
  const pairs = m.policy_stats?.transfer?.pairs
  return <div className="space-y-1 tabular-nums">
    {live && total>0 && <>
      <progress aria-label={l('Шаги','Steps')} className="w-full h-1.5 accent-primary" value={m.step ?? 0} max={total}/>
      <p>{l('Шаг','Step')} {m.step ?? 0} / {total}</p>
    </>}
    {m.policy_transfer_phase && <p>{l('Проверка переноса','Transfer test')} · {m.policy_transfer_done ?? 0}/{m.policy_transfer_total}</p>}
    {point && <p>{l('Валидация','Validation')} · {point.passed}/{point.count}</p>}
    {!!pairs?.length && <p>{l('Перенос до GRPO','Transfer before GRPO')} · {pairs.filter(p=>p.before.passed).length}/{pairs.length}
      {' · '}{l('после','after')} · {pairs.filter(p=>p.after.passed).length}/{pairs.length}</p>}
  </div>
}

function BenchmarkScores({id}:{id:string}) {
  const {data,error} = useQuery({queryKey:['agent-benchmarks',id],queryFn:()=>api.labJob(id)})
  const rows = data?.result?.rows as Array<{benchmark:string;metric:string;value:number;samples:number}>|undefined
  if (error) return <p role="alert">{error.message}</p>
  return <ul className="space-y-1 tabular-nums">{rows?.map((row,i)=><li key={i}>
    {tasks[row.benchmark] ?? row.benchmark} · {row.metric} · {row.value.toFixed(3)} · n={row.samples}
  </li>)}</ul>
}

function PipelineForm({seed,mix}:Props) {
  const l = useCopy()
  const config = useTrainingStore(s=>s.config)
  const [values,set] = useState(settings)
  const [sftRate,setSftRate] = useState('0.0002')
  const [grpoRate,setGrpoRate] = useState('0.00001')
  const [fade,setFade] = useState(true)
  const [replay,setReplay] = useState(true)
  const [selected,select] = useState(['arc_challenge','hellaswag'])
  const [choice,choose] = useState('')
  const queue = useQuery({queryKey:['agent-pipelines'],queryFn:api.labQueue,refetchInterval:5000})
  const jobs = (queue.data?.entries ?? []).filter(r=>r.agent_pipeline)
  const ids = [...new Set(jobs.map(r=>r.agent_pipeline!))].reverse()
  const pipeline = choice || ids[0]
  const current = jobs.filter(r=>r.agent_pipeline===pipeline)
  const active = current.some(r=>['running','queued','dispatching'].includes(r.status))
  const gpu = config.gpu_ids?.[0] ?? 0
  const model = config.base_model_path || config.model_path
  const backend = config.training_backend==='unsloth' ? 'unsloth' : 'models-at-home'
  const precision = config.mixed_precision==='fp16'?'fp16':'bf16'
  const start = useMutation({
    mutationFn:()=>api.agentPipeline({...values,model_path:model,gpu,backend,precision,mix,seed,
      fade,replay,tasks:selected,sft_lr:Number(sftRate),grpo_lr:Number(grpoRate)}),
    onSuccess:data=>{choose(data.pipeline_id);void queue.refetch()},
  })
  const action = useMutation({
    mutationFn:({id,op}:{id:string;op:'cancel'|'retry'})=>api.labQueueAction(id,op),
    onSuccess:()=>queue.refetch(),
  })
  const invalid = !model ? l('Выберите локальную модель.','Select a local model.')
    : mix.length<2 ? l('Отметьте хотя бы две среды выше.','Select at least two environments above.')
    : !valid(seed,0,2147483647) || mix.some(p=>!valid(p.count,1,10000)||!valid(p.validation,1,512))
      || mix.reduce((n,p)=>n+p.count,0)>10000 || mix.reduce((n,p)=>n+p.validation,0)>512
      ? l('Проверьте seed и размеры выборок.','Check seed and split sizes.')
    : ![sftRate,grpoRate].every(rate=>Number(rate)>0 && Number(rate)<=0.01)
      ? l('Скорость обучения должна быть больше 0 и не выше 0.01.','Use learning rates above 0 and up to 0.01.')
    : !valid(values.sft_steps,1,10000)||!valid(values.rounds,2,64)||!valid(values.interval,1,10000)
      ||!valid(values.transfer,0,24)||!valid(values.limit,1,10000)||!valid(values.memory_gib,1,1024)
      ? l('Проверьте ограничения числовых полей.','Check the numeric field limits.')
    : null
  const field = (key:keyof typeof settings,label:string,min=1,max=10000)=>
    <Field label={label} type="number" value={values[key]} min={min} max={max}
      onChange={v=>set(old=>({...old,[key]:Number(v)}))}/>
  const labels:Record<string,string> = {
    queued:l('В очереди','Queued'),dispatching:l('Подготовка','Preparing'),running:l('Выполняется','Running'),
    completed:l('Готово','Completed'),error:l('Ошибка','Failed'),stopped:l('Остановлено','Stopped'),
    interrupted:l('Прервано','Interrupted'),
  }
  return <div className="space-y-4 pt-3 text-xs">
    <p>{l('Отдельный запуск с выбранной моделью, средами и seed. Использует один GPU и собственные настройки ниже. Ручные параметры GRPO сохранятся.',
      'A separate run using the selected model, environments and seed. Uses one GPU and the settings below. Your manual GRPO settings are preserved.')}</p>
    <p className="break-all font-medium">{model || '—'} · GPU {gpu} · {precision} · LoRA r8</p>
    <fieldset disabled={start.isPending} className="space-y-3">
      <h4 className="font-semibold">1 · SFT · Models at Home</h4>
      <p>{l('Эталонные диалоги только из тренировочных задач. Обучение на ответах ассистента.',
        'Reference dialogues from training tasks only. Loss on assistant responses.')}</p>
      <div className="grid grid-cols-2 gap-3">
        {field('sft_steps',l('Шаги SFT','SFT steps'))}
        {field('memory_gib',l('Порог свободной VRAM, GiB','Free VRAM threshold, GiB'),1,1024)}
      </div>
      <h4 className="border-t pt-3 font-semibold">2 · GRPO · {backend} · {values.rounds*values.interval} {l('шагов','steps')}</h4>
      <p>{l('По четыре ответа на запрос. Новые формулировки в каждом раунде.',
        'Four responses per prompt. Varied phrasing in each round.')}</p>
      <div className="grid grid-cols-2 gap-3">
        {field('rounds',l('Раунды GRPO','GRPO rounds'),2,64)}
        {field('interval',l('Шагов на раунд','Steps per round'))}
      </div>
      <label className="flex items-start gap-2"><input type="checkbox" checked={fade} onChange={e=>setFade(e.target.checked)}/>
        {l('Постепенно убирать примеры. Последний раунд без подсказок.',
           'Fade demonstrations. The last round has no worked examples.')}</label>
      <label className="flex items-start gap-2"><input type="checkbox" checked={replay} onChange={e=>setReplay(e.target.checked)}/>
        {l('Повторять сложные задания с другой формулировкой. Учитывать только ошибки на обучении.',
           'Retry difficult tasks with different wording. Use training mistakes only.')}</label>
      <details>
        <summary className="cursor-pointer">{l('Скорость обучения','Learning rates')} · {sftRate} / {grpoRate}</summary>
        <div className="grid grid-cols-2 gap-3 pt-2">
          <Field label="SFT LR" value={sftRate} onChange={setSftRate}/>
          <Field label="GRPO LR" value={grpoRate} onChange={setGrpoRate}/>
        </div>
      </details>
      <h4 className="border-t pt-3 font-semibold">3 · {l('Проверки','Evaluation')}</h4>
      <p>{l('Перенос проверяется до и после GRPO. Внешние тесты оценивают общие навыки итоговой модели. Для загрузки данных может понадобиться сеть.',
        'Transfer runs before and after GRPO. Public benchmarks evaluate general skills on the final model. Dataset downloads may require network access.')}</p>
      <div className="grid grid-cols-2 gap-3">
        {field('transfer',l('Перенос на тип · 0–24','Transfer per family · 0–24'),0,24)}
        {field('limit',l('Примеров на бенчмарк','Cases per benchmark'))}
      </div>
      <div className="flex flex-wrap gap-3">{Object.entries(tasks).map(([id,name])=>
        <label key={id} className="flex items-center gap-1">
          <input type="checkbox" checked={selected.includes(id)}
            onChange={e=>select(e.target.checked?[...selected,id]:selected.filter(t=>t!==id))}/>{name}
        </label>)}</div>
      <p className="text-muted-foreground">{l('Очередь дождётся свободной памяти. Порог не гарантирует, что модель поместится. На диске сохранятся две полные модели и чекпойнты.',
        'The queue waits for free memory. This threshold cannot guarantee a fit. Two full models plus checkpoints will be saved.')}</p>
      {invalid && <p className="text-muted-foreground">{invalid}</p>}
      <Button type="button" disabled={!!invalid || start.isPending || active || (start.isSuccess && !current.length)}
        onClick={()=>start.mutate()}>{start.isPending ? l('Подготовка…','Preparing…') :
          l('Запустить SFT и GRPO','Start SFT and GRPO')}</Button>
    </fieldset>
    {(start.error||queue.error||action.error) && <p role="alert" className="break-words text-destructive">
      {(start.error||queue.error||action.error)?.message}</p>}
    {ids.length>0 && <div className="space-y-2 border-t pt-3">
      <select value={pipeline} aria-label={l('Цепочка запусков','Pipeline run')} className="rounded border bg-background p-2"
        onChange={e=>choose(e.target.value)}>
        {ids.map(id=><option key={id} value={id}>Agent · {id.slice(0,8)}</option>)}
      </select>
      {active && !queue.data?.enabled && <p>{l('Очередь на паузе.','Queue paused.')}</p>}
      {current.map((r,index)=><div key={r.id} className="space-y-1 rounded bg-muted/60 p-2">
        <div className="flex items-center justify-between gap-2"><strong>{r.agent_stage?.toUpperCase()} · {labels[r.status] ?? r.status}</strong>
          {['queued','dispatching','running'].includes(r.status) &&
            <Button type="button" size="sm" variant="outline" disabled={action.isPending}
              onClick={()=>action.mutate({id:r.id,op:'cancel'})}>{l('Отменить этап','Cancel stage')}</Button>}
          {['error','stopped','interrupted'].includes(r.status) && (!index || current[index-1].status==='completed') &&
            <Button type="button" size="sm" variant="outline" disabled={action.isPending}
              onClick={()=>action.mutate({id:r.id,op:'retry'})}>{l('Повторить этап','Retry stage')}</Button>}
        </div>
        {r.reason && <p className="break-words">{r.reason}</p>}
        {r.kind==='llm' && r.run_id && ['running','completed'].includes(r.status) &&
          <StageProgress id={r.run_id} total={Number(r.payload.max_steps)} live={r.status==='running'}/>}
        {r.agent_stage==='benchmark' && r.status==='completed' && r.run_id && <BenchmarkScores id={r.run_id}/>}
      </div>)}
    </div>}
  </div>
}

export function AgentPipeline(props:Props) {
  const l = useCopy()
  const [open,setOpen] = useState(false)
  return <details className="rounded-lg border p-3" onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer font-semibold">{l('Автоматическое обучение','Automated training')} · SFT → GRPO → lm-eval</summary>
    {open && <PipelineForm {...props}/>}
  </details>
}
