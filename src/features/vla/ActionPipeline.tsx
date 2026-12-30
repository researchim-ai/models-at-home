import {useQuery,useMutation} from '@tanstack/react-query'
import {Bot,Play,Square,Flag} from 'lucide-react'
import {api} from '@/api/client'
import {useGpuInfo} from '@/api/hooks'
import type {ActionWorkflow} from '@/api/endpoints/workflows'
import {Button} from '@/components/ui/button'
import {saveBlob,useCopy} from '@/components/lab/Common'
import {WorkflowFrame,NumberField,Timeline} from '@/features/llm/WorkflowBuilder'
import {PipelineDownload} from '@/features/training/PipelineDownload'
import {SimulatorReport} from './SimulatorReport'

export const initialActionWorkflow:ActionWorkflow={
  modality:'vla',environment:'grid',device:'cpu',gpu:0,seed:42,sft_steps:150,policy_steps:10,demonstrations:64,policy_lr:.0001,
  learning_rate:.001,horizon:16,group:4,episodes:8,
}
type Props={draft:ActionWorkflow;edit:(d:ActionWorkflow)=>void;select:(id:string)=>void;selected:string}

export function ActionPipeline(props:Props){
  return <WorkflowFrame {...props}>
    {select=>props.selected?<Results key={props.selected} {...props} select={select}/>:<Editor {...props} select={select}/>}
  </WorkflowFrame>
}

function Editor({draft:d,edit,select}:Props){
  const c=useCopy()
  const devices=useGpuInfo()
  const ready=Object.values(d).every(x=>typeof x!=='number'||Number.isFinite(x))
  const query=useQuery({queryKey:['workflow-plan',d],enabled:ready,retry:false,refetchOnWindowFocus:false,
    queryFn:async({signal})=>{await new Promise(r=>setTimeout(r,300));signal.throwIfAborted();return api.workflowPlan(d,signal)}})
  const plan=ready&&!query.isFetching&&!query.error&&query.data&&'id' in query.data?query.data:undefined
  const start=useMutation({mutationFn:api.workflowStart,onSuccess:j=>select(j.id)})
  const update=(patch:Partial<ActionWorkflow>)=>{start.reset();edit({...d,...patch})}
  const grid=d.environment==='grid'
  return <>
    <Timeline steps={['data','sft','grpo','evaluate']} algorithm="action"/>
    <div className="qs-grid">
      <section>
        <h2><Bot size={17}/> Native VLA · {c('Обучение с нуля','Train from scratch')}</h2>
        <label className="wf-field">{c('Симулятор','Simulator')}
          <select value={d.environment} onChange={e=>update({environment:e.target.value,demonstrations:e.target.value==='grid'?64:8})}>
            <option value="grid">Grid · {c('Движение к цели','Reach the target')}</option>
            {['FetchReach-v4','FetchPush-v4','FetchPickAndPlace-v4','FetchSlide-v4'].map(id=><option key={id}>{id}</option>)}
          </select>
        </label>
        <small>{grid?c('Grid работает локально на CPU. Политика выбирает одно из четырёх направлений.','Grid runs locally on CPU. The policy chooses one of four directions.'):c('Для управления роботом нужны gymnasium-robotics и MuJoCo. Действие состоит из четырёх чисел.','Robot control requires gymnasium-robotics and MuJoCo. Each action has four continuous values.')}</small>
        <div className="wf-fields">
          <NumberField label="Seed" min={0} max={4294967295} value={d.seed} change={seed=>update({seed})}/>
          <label className="wf-field">{c('Устройство','Device')}<select value={d.device==='cpu'?'cpu':d.gpu} onChange={e=>update(e.target.value==='cpu'?{device:'cpu',gpu:0}:{device:'cuda',gpu:Number(e.target.value)})}>
            <option value="cpu">CPU</option>
            {devices.data?.gpus.map(g=><option key={g.id} value={g.id}>GPU {g.id} · {(g.memory_total_gb-g.memory_used_gb).toFixed(1)} GiB</option>)}
          </select></label>
        </div>
        <NumberField label={c('Эпизоды эксперта','Expert episodes')} min={4} max={128} value={d.demonstrations} change={demonstrations=>update({demonstrations})}/>
        <hr/><h2>{c('Обучение по демонстрациям','Behavior cloning')} · BC</h2>
        <small>{c('На каждом шаге политика получает изображение, инструкцию и состояние. Учим её воспроизводить действия эксперта.','The policy learns to imitate expert actions from an image, instruction and state.')}</small>
        <div className="wf-fields">
          <NumberField label={c('Шаги BC','BC steps')} value={d.sft_steps} change={sft_steps=>update({sft_steps})}/>
          <NumberField label="Learning rate" min={1e-8} max={.01} step={.00001} value={d.learning_rate} change={learning_rate=>update({learning_rate})}/>
        </div>
        <hr/><h2>Online GRPO</h2>
        <small>{c('Сравниваем попытки из одной стартовой позиции. Награда учитывает приближение к цели. Один оптимизатор, для каждой фазы задаётся своя начальная скорость обучения.','Attempts share an initial state. Rewards include progress toward the goal. Both phases share one optimizer and have separate initial learning rates.')}</small>
        <div className="wf-fields">
          <NumberField label={c('Шаги GRPO','GRPO steps')} value={d.policy_steps} change={policy_steps=>update({policy_steps})}/>
          <NumberField label="Learning rate · GRPO" min={1e-8} max={.01} step={.00001} value={d.policy_lr} change={policy_lr=>update({policy_lr})}/>
          <NumberField label={c('Попыток на старт','Attempts per start')} min={2} max={16} value={d.group} change={group=>update({group})}/>
          <NumberField label={c('Действий за попытку','Actions per attempt')} max={64} value={d.horizon} change={horizon=>update({horizon})}/>
          <NumberField label={c('Контрольные эпизоды','Evaluation episodes')} max={16} value={d.episodes} change={episodes=>update({episodes})}/>
        </div>
      </section>
      <section className="qs-plan">
        <h2><Flag size={17}/>{c('План запуска','Run plan')}</h2>
        {query.isFetching && <small role="status">{c('Проверяем настройки…','Checking settings…')}</small>}
        {query.error && <p role="alert">{query.error.message}</p>}
        {query.data&&'issue' in query.data && <p role="alert">{query.data.issue}</p>}
        {plan && <>
          <div className="qs-preview"><p>{plan.data.prompt}</p><b>{d.environment} · {plan.gpu.name}</b></div>
          <dl>
            <div><dt>{c('Демонстраций для BC','BC demonstrations')}</dt><dd>{plan.data.train}</dd></div>
            <div><dt>{c('Отложенных демонстраций','Held-out demonstrations')}</dt><dd>{plan.data.test}</dd></div>
            <div><dt>{c('Попыток GRPO','GRPO attempts')}</dt><dd>{d.policy_steps*d.group}</dd></div>
            <div><dt>{c('Контрольных запусков','Evaluation runs')}</dt><dd>3 × {d.episodes}</dd></div>
          </dl>
          <small>{c('Соберём данные при запуске. Сравним успех и сумму наград на одинаковых стартах до обучения, после BC и после GRPO.','Demonstrations are generated at launch. Compare success rates and returns on the same starts before training, after BC and after GRPO.')}</small>
        </>}
        <Button disabled={!plan||start.isPending} onClick={()=>plan&&start.mutate({...d,id:plan.id})}><Play size={15}/>{c('Запустить пайплайн','Run pipeline')}</Button>
        {start.error&&<p role="alert">{start.error.message}</p>}
        {plan&&<div className="wf-download"><PipelineDownload generated kind="workflow" config={{request:d,id:plan.id}} disabled={start.isPending}/></div>}
      </section>
    </div>
  </>
}

function Results({selected,edit,select}:Props){
  const c=useCopy()
  const q=useQuery({queryKey:['workflow',selected],queryFn:()=>api.actionRun(selected),refetchInterval:q=>q.state.data?.running?1000:false})
  const stop=useMutation({mutationFn:()=>api.workflowStop(selected),onSuccess:()=>q.refetch()})
  const run=q.data
  const job=run?.metrics.completed.grpo?.run_id??run?.metrics.current?.run_id
  const stats=useQuery({queryKey:['workflow-metrics',job],queryFn:()=>api.runMetrics(job!),enabled:!!job,refetchInterval:run?.running?2000:false})
  if(q.error)return <p role="alert">{q.error.message}</p>
  if(!run)return <p role="status">{c('Загружаем…','Loading…')}</p>
  const {metrics,summary,request:d}=run
  const steps=metrics.completed
  const evaluation=steps.evaluate
  const phases=[c('До обучения','Initial'),'BC','GRPO']
  return <>
    <Timeline steps={summary.stages} algorithm="action" run={run}/>
    <div className="qs-grid">
      <section>
        <h2>Native VLA · {d.environment} · {run.status}</h2>
        {(['sft','grpo'] as const).map(s=>{
          const m=steps[s]??(run.stage===s?metrics.current:undefined)
          return <div className="wf-step" key={s}><b>{s==='sft'?'BC':'GRPO'}</b> {m?.step??0} / {s==='sft'?d.sft_steps:d.policy_steps}
            {m?.loss!=null&&<small> · Loss {m.loss.toFixed(5)}</small>}
            <progress className="w-full" value={m?.step??0} max={s==='sft'?d.sft_steps:d.policy_steps}/>
          </div>
        })}
        {steps.grpo?.max_grad_norm===0 && <p role="alert">{c('Все градиенты GRPO нулевые. Попробуйте увеличить число попыток или горизонт.','All GRPO gradients were zero. Try more attempts or a longer horizon.')}</p>}
        {steps.data?.dataset&&<small className="select-all">{c('Данные','Data')} · {steps.data.dataset}</small>}
        {steps.grpo?.policy&&<small className="select-all">{c('Политика','Policy')} · {steps.grpo.policy}</small>}
        {(metrics.error||stop.error)&&<p role="alert">{metrics.error||stop.error?.message}</p>}
        {run.running?<Button variant="outline" disabled={stop.isPending} onClick={()=>stop.mutate()}><Square size={13}/>{c('Остановить','Stop')}</Button>:
          <Button variant="outline" onClick={()=>{edit(d);select('')}}>{c('Изменить копию','Edit a copy')}</Button>}
        <div className="wf-download"><PipelineDownload kind="workflow" generated config={{request:d,id:summary.id}} disabled={run.running}/></div>
      </section>
      <section>
        <h2>{c('Сравнение в симуляторе','Simulator comparison')}</h2>
        {!evaluation&&<small>{c('После обучения здесь появятся результаты для трёх версий политики.','All three policy versions will appear here after training.')}</small>}
        {evaluation?.episodes?.map((row,i)=><details key={row.step} className="wf-episodes">
          <summary>{phases[i]} · {c('Успех','Success')} {(100*row.success).toFixed(1)}% · {c('Средняя награда','Mean return')} {row.mean_return.toFixed(3)}</summary>
          {row.episodes.map(e=><div key={e.seed} className="qs-row justify-between"><small>Seed {e.seed}</small><span>{e.success?'✓':'×'} · {c('Шаги','Steps')} {e.steps} · {e.total.toFixed(3)}</span></div>)}
        </details>)}
        {evaluation&&<Button variant="outline" onClick={()=>saveBlob(new Blob([JSON.stringify(evaluation,null,2)],{type:'application/json'}),'vla-'+selected+'.json')}>{c('Скачать отчёт','Download report')}</Button>}
      </section>
    </div>
    {stats.data?.metrics && <div className="mt-4"><SimulatorReport metrics={stats.data.metrics}/></div>}
  </>
}
