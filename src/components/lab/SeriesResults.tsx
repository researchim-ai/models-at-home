import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import type {QueueEntry} from '@/api/lab-types'
import {api} from '@/api/client'
import {Button} from '@/components/ui/button'
import {Choice, saveBlob, useCopy} from './Common'

export function SeriesResults({entries}:{entries:QueueEntry[]}) {
  const l = useCopy()
  const [picked,setPicked] = useState('')
  const ids = [...new Set(entries.flatMap(e=>e.series_id?[e.series_id]:[]))].reverse()
  const id = ids.includes(picked)?picked:ids[0]
  const report = useQuery({queryKey:['series-report',id],queryFn:()=>api.labSeriesReport(id),
    enabled:!!id,refetchInterval:5000})
  if (!id) return null
  return <section className="space-y-3 rounded-lg border border-border bg-card p-4 text-sm">
    <Choice label={l('Результаты серии','Series results')} value={id} onChange={setPicked}
      options={ids.map(value=>({value,label:entries.find(e=>e.series_id===value)?.name+' · '+value.slice(0,8)}))}/>
    {report.error && <p role="alert">{report.error.message}</p>}
    {report.data && <>
      <div className="max-h-80 overflow-auto"><table className="w-full text-left text-xs tabular-nums">
        <thead><tr>{['Method','LR','Seed',l('Статус','Status'),l('Метрики','Metrics')].map(h=><th key={h} className="p-2">{h}</th>)}</tr></thead>
        <tbody>{report.data.rows.map((r,i)=><tr className="border-t border-border" key={i}>
          <td className="p-2">{r.algorithm} · {r.kind}</td><td className="p-2">{r.learning_rate}</td><td className="p-2">{r.seed}</td>
          <td className="p-2">{r.status} {r.partial && r.status==='completed' && l('· неполный результат','· incomplete result')} {r.reason}<div className="text-muted-foreground">{r.run_id}</div></td>
          <td className="p-2">{r.step!=null && 'Step '+r.step}{r.limit && 'Limit '+r.limit}
            {r.scores.map((s,j)=><div key={j}>{s.benchmark} / {s.task} · {s.metric} {s.value.toFixed(4)}</div>)}</td>
        </tr>)}</tbody>
      </table></div>
      {!!report.data.summary.length && <div className="space-y-1">
        <h3 className="font-medium">{l('Завершённые запуски · среднее и стандартное отклонение по seed','Completed runs · mean and standard deviation across seeds')}</h3>
        {report.data.summary.map((s,i)=><div key={i} className="text-xs">{s.algorithm} · LR {s.learning_rate} · {s.benchmark} / {s.task} · {s.metric} · {s.mean.toFixed(4)} {s.sd!=null && '± '+s.sd.toFixed(4)} · n={s.count}</div>)}
      </div>}
      <Button variant="outline" onClick={()=>void saveBlob(new Blob([JSON.stringify(report.data,null,2)],{type:'application/json'}),'series-'+id+'.json')}>{l('Скачать отчёт','Download report')} · JSON</Button>
    </>}
  </section>
}
