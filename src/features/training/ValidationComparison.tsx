import { useState } from 'react'
import type { ValidationCase } from '@/api/types'
import { saveBlob, useCopy } from '@/components/lab/Common'
import { Button } from '@/components/ui/button'
import { Select } from '@/components/ui/select'

type Props = {
  before?: ValidationCase[]
  after?: ValidationCase[]
  threshold: number
  compareRuns?: boolean
}

function Outcome({item}: {item: ValidationCase}) {
  const l = useCopy()
  const reason = item.passed ? l('Зачёт', 'Pass')
    : item.answered === false ? l('Нет ответа', 'No answer')
    : item.eligible === false ? l('Не выполнены действия', 'Required actions missing')
    : l('Ниже порога', 'Below threshold')
  return <td className="min-w-36 p-2 align-top">
    <div>{reason} · {Number(item.reward.toFixed(3))}</div>
    <div className="text-muted-foreground">
      {item.tokens} {l('ток.', 'tokens')}
      {item.tools && (item.tools.length
        ? ' · ' + item.tools.map(t => t.slice(0,-1) + (t.endsWith('+') ? ' ✓' : ' ×')).join(' · ')
        : l(' · без вызовов',' · no calls'))}
    </div>
  </td>
}

export function ValidationComparison({before, after, threshold, compareRuns}: Props) {
  const l = useCopy()
  const [filter, setFilter] = useState('all')
  const [task, setTask] = useState('')
  const [expanded, setExpanded] = useState(false)
  if (!before?.length || before.length !== after?.length || before.some((v,i) => v.task !== after[i].task)) return null
  const labels = {
    gained: compareRuns ? l('Только B','B only') : l('Теперь решены','Now passing'),
    lost: compareRuns ? l('Только A','A only') : l('Были решены','Regressions'),
    both: l('Два зачёта','Both passed'),
    neither: l('Две ошибки','Both failed'),
  }
  const rows = before.map((a,i) => {
    const b = after[i]
    const outcome = a.passed ? (b.passed ? 'both' : 'lost') : (b.passed ? 'gained' : 'neither')
    return {index:i+1, task:a.task, outcome, before:a, after:b} as const
  })
  const tasks = [...new Set(rows.map(r => r.task).filter(Boolean))]
  const subset = rows.filter(r => !task || r.task === task)
  const visible = subset.filter(r => filter === 'all' || filter === r.outcome)
  const count = (key: string) => subset.filter(r => r.outcome === key).length
  const columns = compareRuns ? ['A','B'] : [l('До обучения','Baseline'), l('Сейчас','Latest')]
  function download() {
    const data = JSON.stringify({columns, threshold, rows: visible}, null, 2)
    void saveBlob(new Blob([data], {type:'application/json'}), 'validation-comparison.json')
  }
  return <details className="rounded-lg border p-3 text-xs" onToggle={e => setExpanded(e.currentTarget.open)}>
    <summary className="cursor-pointer font-medium">
      {l('По заданиям','By example')} · {labels.gained} {count('gained')} · {labels.lost} {count('lost')}
      {task && ' · ' + task}
    </summary>
    {expanded && <div className="mt-3 space-y-3">
      <p className="text-muted-foreground">{l(
        'Зачёт при награде от ' + threshold + '. Номер соответствует порядку в проверочной выборке. ✓ и × показывают результат вызова инструмента.',
        'Passing reward ≥ ' + threshold + '. Numbers follow validation order. ✓ and × indicate successful and failed tool calls.',
      )}</p>
      <div className="flex flex-wrap gap-2">
        {tasks.length > 1 && <Select className="w-auto max-w-full" value={task} aria-label={l('Задача','Task')}
          options={[{value:'',label:l('Все задачи','All tasks')},...tasks.map(value=>({value,label:value}))]}
          onChange={event => setTask(event.target.value)}/>}
        <Select className="w-auto max-w-full" value={filter} aria-label={l('Результат','Outcome')}
          options={[{value:'all',label:l('Все результаты','All outcomes')+' · '+subset.length},
            ...Object.entries(labels).map(([value,label])=>({value,label:label+' · '+count(value)}))]}
          onChange={event => setFilter(event.target.value)}/>
        <Button type="button" variant="outline" disabled={!visible.length} onClick={download}>
          {l('Скачать выборку','Download selection')} · JSON
        </Button>
      </div>
      {visible.length ? <div className="max-h-72 overflow-auto">
        <table className="w-full text-left tabular-nums">
          <thead className="sticky top-0 bg-card"><tr>{['#', ...columns, l('Итог','Result')].map(t=>
            <th key={t} className="p-2">{t}</th>)}</tr></thead>
          <tbody>{visible.map(row=><tr key={row.index} className="border-t">
            <th scope="row" className="max-w-40 break-words p-2 text-left font-medium">#{row.index} {row.task}</th>
            <Outcome item={row.before}/><Outcome item={row.after}/>
            <td className={row.outcome==='lost' ? 'p-2 text-destructive' : 'p-2'}>{labels[row.outcome]}</td>
          </tr>)}</tbody>
        </table>
      </div> : <p>{l('Таких заданий нет.','No matching examples.')}</p>}
    </div>}
  </details>
}
