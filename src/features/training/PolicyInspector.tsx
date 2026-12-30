import {TrajectoryExport} from './TrajectoryExport'
import {useState} from 'react'
import {useMutation, useQuery} from '@tanstack/react-query'
import {ChevronRight, ScanSearch} from 'lucide-react'
import {api} from '@/api/client'
import type {PolicyRow, PolicySnapshot} from '@/api/policy-inspector'
import {Button} from '@/components/ui/button'
import {saveBlob, useCopy} from '@/components/lab/Common'

const number = (v?:number|null) => v == null ? '—' : Number(v.toPrecision(5)).toString()
const percent = (part:number, total:number) => total ? (100*part/total).toFixed(1)+'%' : '—'
const cell = 'px-2 py-2 text-right tabular-nums whitespace-nowrap'
const comparisons = ['grpo','dr_grpo','loo_grpo','rank_grpo']

function Replay({rewards, position}:{rewards:number[],position:number|null}) {
  const l = useCopy()
  const [values,setValues] = useState(rewards.map(String))
  const scores = values.map(Number)
  const valid = values.every((v,i)=>v.trim() && Number.isFinite(scores[i]) && Math.abs(scores[i])<=1000)
  const test = useMutation({mutationFn:()=>api.compareAdvantages(comparisons,scores)})
  return <details className="rounded-lg border border-border p-3">
    <summary className="cursor-pointer font-medium">{l('Сравнить преимущества на этой группе','Compare advantages on this group')}</summary>
    <p className="my-2 text-muted-foreground">{l(
      'Здесь все награды группы, включая ответы из других шагов. Измените оценку и сравните сигнал для каждого ответа. Расчёт на CPU не меняет веса и историю.',
      'All rewards in this group, including responses from other updates. Edit a reward to compare the learning signal. CPU calculations leave weights and history untouched.',
    )}</p>
    <div className="flex flex-wrap gap-2">
      {values.map((v,i)=><label key={i} className="flex items-center gap-1">
        #{i+1}<input type="number" step="any" min={-1000} max={1000} value={v} disabled={test.isPending}
          className="w-24 rounded border border-border bg-background p-1.5" onChange={e=>{
            setValues(values.map((old,j)=>j===i?e.target.value:old))
            test.reset()
          }}/>
      </label>)}
    </div>
    {!valid&&<p role="alert">{l('Введите числа от −1000 до 1000.','Enter numbers between −1000 and 1000.')}</p>}
    <div className="mt-3 flex flex-wrap gap-2">
      <Button size="sm" disabled={!valid||test.isPending} onClick={()=>test.mutate()}>
        {test.isPending?l('Считаем…','Calculating…'):l('Пересчитать','Recalculate')}
      </Button>
      <Button size="sm" variant="outline" disabled={test.isPending} onClick={()=>{setValues(rewards.map(String));test.reset()}}>
        {l('Исходные награды','Original rewards')}
      </Button>
    </div>
    {test.error&&<p role="alert">{test.error.message}</p>}
    {test.data&&<div className="overflow-auto"><table className="w-full">
      <thead><tr><th className="text-left">Advantage</th>{scores.map((_,i)=><th className={cell} key={i}>#{i+1}</th>)}</tr></thead>
      <tbody>{test.data.map(r=><tr key={r.id} className="border-t border-border">
        <th className="text-left uppercase">{r.id.replaceAll('_',' ')}</th>
        {r.advantages.map((v,i)=><td key={i} className={cell+(i===position?' bg-muted font-semibold':'')}>{number(v)}</td>)}
      </tr>)}</tbody>
    </table></div>}
  </details>
}

function Tokens({row,step}:{row:PolicyRow;step:PolicySnapshot}) {
  const l = useCopy()
  return <details className="rounded-lg border border-border p-3">
    <summary className="cursor-pointer font-medium">{l('Логарифмы вероятностей','Log probabilities')} · {l('первые позиции','first positions')} ({row.ids.length})</summary>
    <p className="mt-2 text-muted-foreground">{l(
      'Old — при оценке сгенерированного ответа, Current — перед обновлением весов, Ref — эталонная модель. Наблюдения среды исключены из градиента и статистики.',
      'Old is the rollout scoring pass, Current is before the update and Ref is the reference model. Observations are excluded from gradients and statistics.',
    )}</p>
    {row.sampler_gap!=null&&<p>Sampler · mean |log p − log p old| = {number(row.sampler_gap)}</p>}
    <div className="mt-2 max-h-60 overflow-auto">
      <table className="w-full">
        <thead className="sticky top-0 bg-card"><tr>{['#','ID',l('Токен','Token'),l('Источник','Source'),'Old','Current','Ref',...(row.sampler?['Sampler']:[]),...(row.correction?[l('Вес IS','IS weight')]:[]),'Ratio'].map(v=><th className={cell} key={v}>{v}</th>)}</tr></thead>
        <tbody>{row.ids.map((id,i)=>{
          const ratio = Math.exp(Math.min(20,Math.max(-20,row.current[i]-row.old[i])))
          const out = row.mask[i] && (ratio<step.low||ratio>step.high)
          return <tr key={i} className="border-t border-border">
            <td className={cell}>{i+1}</td><td className={cell}>{id}</td>
            <td className={cell}><code>{row.pieces?.[i]??'—'}</code></td>
            <td className={cell}>{row.mask[i]?l('Модель','Model'):l('Среда','Environment')}</td>
            {[row.old[i],row.current[i],row.reference?.[i],...(row.sampler?[row.sampler[i]]:[]),...(row.correction?[row.correction[i]]:[])].map((v,j)=><td key={j} className={cell}>{row.mask[i]?number(v):'—'}</td>)}
            <td className={cell+(out?' font-semibold text-primary':'')}>{out?'! ':''}{row.mask[i]?number(ratio):'—'}</td>
          </tr>
        })}</tbody>
      </table>
    </div>
  </details>
}

function Update({step}:{step:PolicySnapshot}) {
  const l = useCopy()
  const [selected,select] = useState(0)
  const row = step.rows[selected]
  const group = step.groups[row.group]
  const stats = [
    [l('Ответы','Responses'),step.responses],
    [l('Токены действий','Action tokens'),step.tokens],
    [l('За границами','Outside bounds'),percent(step.outside,step.tokens)],
    [l('Нулевой advantage','Zero advantage'),percent(step.zero_advantages,step.responses)],
    ['Mean |Δ log p|',number(step.mean_abs_delta)],
    [l('Макс. возраст, шагов','Max age in steps'),step.max_age??'—'],
  ]
  return <div className="space-y-3">
    <div className="grid grid-cols-2 gap-2 md:grid-cols-3 xl:grid-cols-6">
      {stats.map(([label,value])=><div key={label} className="rounded-lg bg-muted p-2.5">
        <p className="text-muted-foreground">{label}</p><p className="mt-1 text-base font-semibold tabular-nums">{value}</p>
      </div>)}
    </div>
    <p className="text-muted-foreground">{l(
      'Доля токенов, для которых отношение Current / Old выходит за интервал',
      'Share of action tokens whose Current / Old probability ratio falls outside',
    )} [{number(step.low)}, {number(step.high)}]. {l('Это диагностика отношения вероятностей. Правило ограничения зависит от алгоритма.','This is a ratio diagnostic. Actual clipping depends on the objective.')}</p>
    {step.zero_advantages===step.responses&&<p role="status" className="rounded border border-border p-2">{l(
      'У всех ответов в обновлении нулевой advantage. Проверьте награды всей группы и формат ответа. Другие части loss могут по-прежнему давать градиент.',
      'All responses in this update have zero advantage. Check the original group rewards and response format. Other loss terms may still produce gradients.',
    )}</p>}
    {!!step.max_age&&<p className="text-muted-foreground">{l(
      'Часть ответов сгенерирована до предыдущих обновлений. Такое бывает при разделении группы между шагами или повторах NGU.',
      'Some responses came from older weights. This can happen when a group spans multiple steps or NGU uses earlier attempts.',
    )}</p>}
    {step.rows.length<step.responses&&<p>{l('Показаны первые','Showing the first')} {step.rows.length} / {step.responses}</p>}
    <div className="max-h-60 overflow-auto rounded-lg border border-border">
      <table className="w-full">
        <thead className="sticky top-0 bg-card"><tr>{[l('Группа · ответ','Group · response'),'Reward','Advantage',l('Токены','Tokens'),l('Вклад в loss','Weighted loss'),l('Версия весов','Policy version')].map(v=><th key={v} className={cell}>{v}</th>)}</tr></thead>
        <tbody>{step.rows.map((r,i)=><tr key={i} className={'border-t border-border cursor-pointer hover:bg-muted '+(i===selected?'bg-primary/10':'')} onClick={()=>select(i)}>
          <td className={cell}><button type="button" className="font-semibold underline underline-offset-2" aria-pressed={i===selected}>
            {r.group} · #{r.position==null?'?':r.position+1}</button></td>
          <td className={cell}>{number(r.reward)}</td><td className={cell}>{number(r.advantage)}</td>
          <td className={cell}>{r.tokens}</td><td className={cell}>{number(r.loss)}</td><td className={cell}>{r.version??'—'}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <div className="rounded-lg bg-muted/60 p-3 space-y-2">
      <p className="font-medium">{l('Запрос','Prompt')} · {group.index+1}</p>
      <p className="whitespace-pre-wrap break-words">{group.prompt||'—'}</p>
      {!!row.calls?.length&&<ol className="space-y-1">{row.calls.map((call,i)=><li className="break-all font-mono" key={i}>
        {call.found?'✓':'×'} {call.tool??'LOOKUP'} {call.key} {call.state&&<span>{call.state} → {call.next_state}</span>} {call.goal&&l('Цель достигнута','Goal reached')}
        {call.frame_tokens && <span className="ml-2">{l('Новый кадр','New frame')} · {call.frame_tokens} {l('токенов','tokens')}</span>}
        {call.observation!=null && <p className="pl-4 text-muted-foreground whitespace-pre-wrap">{call.observation}{call.truncated?'…':''}</p>}
      </li>)}</ol>}
      {row.more_calls && <p>{l('Показаны только первые 8 вызовов','Only the first 8 calls are shown')}</p>}
      <p className="font-medium">{l('Ответ','Response')} · {row.outside}/{row.tokens} {l('вне интервала','outside bounds')}</p>
      <pre className="max-h-44 overflow-auto whitespace-pre-wrap break-all">{row.text||l('Пустой ответ','Empty response')}{row.shortened?'…':''}</pre>
    </div>
    <TrajectoryExport key={selected} step={step} row={row}/>
    {row.pieces?.length ? <div className="space-y-2">
      <p className="text-muted-foreground">{l('Начало последовательности · цвет показывает изменение вероятности','Start of sequence · color shows the change in probability')}</p>
      <div className="flex flex-wrap gap-1">{row.pieces.map((piece,i)=>{
        const delta=row.current[i]-row.old[i]
        const up=delta>0
        const title=!row.mask[i]?l('Наблюдение среды','Environment observation'):'Δ log p = '+number(delta)
        return <code key={i} title={title} className={'rounded px-1.5 py-1 break-all '+(
          !row.mask[i]?'border border-dashed border-border text-muted-foreground':
          Math.abs(delta)<.00001?'bg-muted':up?'bg-emerald-500/15 text-emerald-800 dark:text-emerald-300':'bg-rose-500/15 text-rose-800 dark:text-rose-300'
        )}>{row.mask[i]&&Math.abs(delta)>=.00001?(up?'+ ':'− '):''}{piece}</code>
      })}</div>
    </div>:null}
    <Tokens row={row} step={step}/>
    {group.rewards && group.rewards.length>=2 && <Replay key={row.group} rewards={group.rewards} position={row.position}/>}
  </div>
}

export function PolicyInspector({runId,live=false}:{runId:string;live?:boolean}) {
  const l = useCopy()
  const [open,setOpen] = useState(false)
  const [chosen,setChosen] = useState<number>()
  const [paused,pause] = useState(false)
  const query = useQuery({
    queryKey:['policy-steps',runId,chosen], queryFn:()=>api.policySteps(runId,chosen),
    enabled:open, refetchInterval:open&&live&&!paused&&chosen==null?4000:false,refetchOnWindowFocus:false,retry:false,
  })
  const data = query.data
  const snapshot = data?.snapshot
  return <section className="min-w-0 rounded-xl border border-border bg-card text-xs">
    <button type="button" className="flex w-full items-center gap-2 p-4 text-sm font-medium" onClick={()=>setOpen(!open)} aria-expanded={open}>
      <ScanSearch className="size-4 text-primary"/>{l('Инспектор посттренинга','Post-training inspector')}
      <ChevronRight className={'ml-auto size-4 '+(open?'rotate-90':'')}/>
    </button>
    {open&&<div className="px-4 pb-4 space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <select className="rounded-md border border-border bg-background p-2" aria-label={l('Шаг оптимизатора','Optimizer step')}
          value={chosen??''} onChange={e=>{pause(false);setChosen(Number(e.target.value)||undefined)}}>
          <option value="">{l('Последний шаг','Latest update')}</option>
          {data?.steps.map(n=><option key={n} value={n}>{l('Шаг','Step')} {n}</option>)}
        </select>
        {snapshot&&<span className="font-medium uppercase">{snapshot.algorithm.replaceAll('_',' ')} · {snapshot.step}</span>}
        <Button size="sm" variant="outline" className="ml-auto" onClick={()=>void query.refetch()}>{l('Обновить','Refresh')}</Button>
      </div>
      {snapshot&&<div className="flex flex-wrap gap-2">
        {live&&chosen==null&&<Button size="sm" variant="outline" onClick={()=>{pause(!paused);if(paused)void query.refetch()}}>{paused?l('Следить за обучением','Follow training'):l('Закрепить шаг','Pin this step')}</Button>}
        <Button size="sm" variant="outline" onClick={()=>void saveBlob(new Blob([JSON.stringify(snapshot,null,2)],{type:'application/json'}),runId+'-step-'+snapshot.step+'.json')}>
          {l('Скачать снимок · JSON','Download snapshot · JSON')}
        </Button>
      </div>}
      {query.isLoading&&<p>{l('Загрузка…','Loading…')}</p>}
      {query.error&&<p role="alert">{query.error.message}</p>}
      {data&&!snapshot&&<p className="text-muted-foreground">{l('Нет записи для этого шага. Сохраняются последние 64 обновления нативных алгоритмов с группами ответов.','No snapshot for this step. The inspector retains the last 64 native rollout updates.')}</p>}
      {snapshot&&<div onFocusCapture={()=>{if(live&&chosen==null)pause(true)}}><Update key={snapshot.step} step={snapshot}/></div>}
    </div>}
  </section>
}
