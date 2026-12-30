import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import type {QueueEntry} from '@/api/lab-types'
import {api} from '@/api/client'
import {Button} from '@/components/ui/button'
import {Choice, saveBlob, useCopy} from './Common'

export function SeriesResults({entries=[], seriesId}:{entries?:QueueEntry[];seriesId?:string}) {
  const l = useCopy()
  const [picked,setPicked] = useState('')
  const ids = [...new Set(entries.flatMap(e=>e.series_id?[e.series_id]:[]))].reverse()
  const id = seriesId || (ids.includes(picked)?picked:ids[0])
  const report = useQuery({queryKey:['series-report',id],queryFn:()=>api.labSeriesReport(id),
    enabled:!!id,refetchInterval:5000})
  if (!id) return null
  return <section className="space-y-3 rounded-lg border border-border bg-card p-4 text-sm">
    {seriesId?<header className="flex flex-wrap gap-3 justify-between">
      <strong>{l('Серия экспериментов','Experiment series')} · {id.slice(0,8)}</strong>
      <Link to="/jobs" className="underline">{l('Управление очередью','Manage queue')}</Link>
      <Link to="/experiments" className="underline">{l('Все эксперименты','All experiments')}</Link>
    </header>:<Choice label={l('Результаты серии','Series results')} value={id} onChange={setPicked}
      options={ids.map(value=>({value,label:entries.find(e=>e.series_id===value)?.name+' · '+value.slice(0,8)}))}/>}
    {report.isLoading&&<p role="status">{l('Загружаю серию…','Loading series…')}</p>}
    {report.error && <p role="alert">{report.error.message}</p>}
    {report.data && <>
      {!seriesId&&<Link className="underline" to={'/experiments?series='+id}>{l('Открыть сравнение запусков','Compare runs in Experiments')}</Link>}
      {report.data.queue_enabled===false&&report.data.rows.some(row=>row.status==='queued')&&
        <p role="status" className="rounded border p-2 text-sm">{l('Очередь на паузе. Включите её в разделе задач.','Queue paused. Enable it in Jobs to start training.')}</p>}
      {!report.data.rows.length&&<p>{l('Запуски не найдены в очереди.','No runs found in the queue.')}</p>}
      {report.data.rows.some(row=>row.blocks!=null)&&<p className="text-xs text-muted-foreground">
        {l('Сопоставляйте варианты при одинаковых LR и seed. Разница loss рассчитана относительно текущей модели. Отрицательная разница означает меньший loss.',
           'Compare variants at matching LR and seed. Loss deltas use the current graph as the baseline. Negative means lower loss.')}
      </p>}
      <div className="max-h-80 overflow-auto"><table className="w-full text-left text-xs tabular-nums">
        <thead><tr>{[l('Вариант','Variant'),'LR','Seed',l('Статус','Status'),l('Метрики','Metrics')].map(h=><th key={h} className="p-2">{h}</th>)}</tr></thead>
        <tbody>{report.data.rows.map((r,i)=><tr className="border-t border-border" key={i}>
          <td className="p-2">{r.algorithm} · {r.kind}
            {r.blocks!=null&&<div className="text-muted-foreground">{r.blocks} {l('бл.','blocks')} · h={r.hidden_size}</div>}</td><td className="p-2">{r.learning_rate}</td><td className="p-2">{r.seed}</td>
          <td className="p-2">{r.status} {r.partial && r.status==='completed' && l('· неполный результат','· incomplete result')} {r.reason}<div className="text-muted-foreground">{r.run_id}</div></td>
          <td className="p-2">{r.step!=null && 'Step '+r.step}{r.limit && 'Limit '+r.limit}
            {r.loss_delta!=null&&<div className="font-semibold">Δ loss {r.loss_delta>0?'+':''}{r.loss_delta.toFixed(5)}</div>}
            {r.scores.map((s,j)=><div key={j}>{s.benchmark} / {s.task} · {s.metric} {s.value?.toFixed(4)??'—'}</div>)}</td>
        </tr>)}</tbody>
      </table></div>
      {!!report.data.summary.length && <div className="space-y-1">
        <h3 className="font-medium">{l('Завершённые запуски · среднее и стандартное отклонение по seed','Completed runs · mean and standard deviation across seeds')}</h3>
        {report.data.summary.map((s,i)=><div key={i} className="text-xs">{s.algorithm} · LR {s.learning_rate} · {s.benchmark} / {s.task} · {s.metric} · {s.mean?.toFixed(4)??'—'} {s.sd!=null && '± '+s.sd.toFixed(4)} · n={s.count}</div>)}
      </div>}
      <Button variant="outline" onClick={()=>void saveBlob(new Blob([JSON.stringify(report.data,null,2)],{type:'application/json'}),'series-'+id+'.json')}>{l('Скачать отчёт','Download report')} · JSON</Button>
    </>}
  </section>
}
