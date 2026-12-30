import {TraceViewer} from '@/components/benchmarking/TraceViewer'
import {useQuery} from '@tanstack/react-query'
import {api} from '@/api/client'
import {saveBlob,useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'
import type {Benchmark,Run} from '@/api/endpoints/workflows'

export function BenchmarkFields({value:b,change}:{value?:Benchmark|null;change:(b:Benchmark|null)=>void}){
  const c=useCopy()
  const tasks=useQuery({queryKey:['workflow-tasks'],queryFn:api.workflowTasks,enabled:!!b,staleTime:60000})
  return <>
    <hr/>
    <label><input type="checkbox" checked={!!b} onChange={e=>change(e.target.checked?{tasks:['arc_easy'],limit:10,device:'cuda'}:null)}/> {c('Бенчмарки после обучения','Benchmark after training')}</label>
    {b && <>
      <small>{c('До пяти тестов на итоговом адаптере. lm-eval использует zero-shot и может скачать датасеты. Для оценки на GPU нужны полные веса в FP16 даже после QLoRA.','Run up to five zero-shot lm-eval tasks on the final adapter. Datasets may download. GPU evaluation uses FP16 weights even after QLoRA.')}</small>
      {tasks.error && <p role="alert">{tasks.error.message}</p>}
      <div className="wf-task-list">{tasks.data?.map(task=>{
        const active=b.tasks.includes(task.id)
        return <label key={task.id} title={task.metric}><input type="checkbox" checked={active}
          disabled={!active && b.tasks.length>=5}
          onChange={()=>change({...b,tasks:active?b.tasks.filter(t=>t!==task.id):[...b.tasks,task.id]})}/> {task.name}</label>
      })}</div>
      {!b.tasks.length && <small role="alert">{c('Выберите хотя бы один тест','Select at least one task')}</small>}
      {(!Number.isInteger(b.limit)||b.limit<1||b.limit>500) && <small role="alert">{c('Укажите от 1 до 500 примеров на тест','Choose 1 to 500 samples per task')}</small>}
      <div className="wf-fields">
        <label className="wf-field">{c('Примеров на тест','Samples per task')}<input type="number" min="1" max="500" value={Number.isNaN(b.limit)?'':b.limit} onChange={e=>change({...b,limit:e.currentTarget.valueAsNumber})}/></label>
        <label className="wf-field">{c('Устройство оценки','Evaluation device')}<select value={b.device} onChange={e=>change({...b,device:e.target.value==='cpu'?'cpu':'cuda'})}>
          <option value="cuda">{c('GPU обучения','Training GPU')}</option><option value="cpu">CPU · FP32</option>
        </select></label>
      </div>
    </>}
  </>
}

export function BenchmarkResults({run}:{run:Run}){
  const c=useCopy()
  const result=run.benchmark
  const traces=<TraceViewer id={'workflow_'+run.id} running={run.running} tasks={run.request.benchmark?.tasks??[]}/>
  if(!result)return <div className="wf-report">{traces}</div>
  return <><section className="wf-report">
    <div className="qs-row justify-between">
      <h2>lm-eval {result.harness_version} · {c('Итоговый адаптер','Final adapter')}</h2>
      <Button variant="outline" size="sm" onClick={()=>saveBlob(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}),'benchmark-'+run.id+'.json')}>{c('Скачать метрики','Download metrics')}</Button>
    </div>
    <small>{c('Подвыборка до','Subset of up to')} {result.protocol.limit} {c('примеров на тест','samples per task')} · zero-shot · {result.protocol.device.toUpperCase()}</small>
    {result.tasks.map(t=>t.error && <p role="alert" key={t.id}>{t.id} · {t.error}</p>)}
    {result.rows.map(row=><div key={row.task+row.metric} className="wf-answer"><b>{row.task}</b><span>{row.metric} · n={row.samples??'—'}</span><strong>{row.value.toFixed(4)}</strong></div>)}
    <small className="select-all">{run.metrics.completed.benchmark?.report}</small>
  </section><div className="wf-report">{traces}</div></>
}
