import { ValidationComparison } from './ValidationComparison'
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '@/api/client'
import type { MetricsSnapshot, TrainingRun } from '@/api/types'
import { Select } from '@/components/ui/select'

type Stats = NonNullable<MetricsSnapshot['policy_stats']>

function useReport(id: string) {
  return useQuery({
    queryKey: ['policy-comparison', id],
    enabled: !!id,
    queryFn: async () => (await api.runMetrics(id)).metrics?.policy_stats ?? null,
  })
}

export function ComparisonResults({a,b}: {a:Stats; b:Stats}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const same = a.protocol && a.protocol === b.protocol
  const aligned = a.tokens === b.tokens && a.tokens != null
  return <div className="space-y-3">
    {!same && <p role="status" className="text-warning">{ru
      ? 'Различаются данные, модель или настройки проверки. Сравнение наград может ввести в заблуждение.'
      : 'Data, model or evaluation settings differ. Scores may not be comparable.'}</p>}
    {!aligned && <p className="text-muted-foreground">{ru
      ? 'Число сгенерированных токенов различается. Сравнивайте близкие точки графика.'
      : 'Token counts differ. Compare points at similar token counts.'}</p>}
    <div className="overflow-auto"><table className="w-full text-right tabular-nums">
      <thead><tr>{['',ru?'Токены':'Tokens',ru?'Лимит':'Limit',ru?'Начало':'Start',ru?'Конец':'End',ru?'Лучшая':'Best','Δ'].map(label=>
        <th key={label} className="whitespace-nowrap px-2 py-1 font-medium">{label}</th>)}</tr></thead>
      <tbody>{[a,b].map((stats,index)=>{
        const start = stats.history![0].reward
        const end = stats.history!.at(-1)!.reward
        return <tr key={index} className="border-t">
          <th className="px-2 py-2" style={{color:index?'#338783':'#d73535'}}>{index?'B':'A'}</th>
          {[stats.tokens ?? 0, stats.budget || '—', start.toFixed(3), end.toFixed(3),
            stats.best?.reward.toFixed(3) ?? '—', (end-start).toFixed(3)].map((value,i)=>
            <td key={i} className="px-2">{value}</td>)}
        </tr>
      })}</tbody>
    </table></div>
    {same && a.history!.at(-1)!.threshold === b.history!.at(-1)!.threshold &&
      <ValidationComparison compareRuns before={a.latest_cases} after={b.latest_cases}
        threshold={a.history!.at(-1)!.threshold}/>}
    {same && [a,b].every(s => s.history!.every(p => p.training_tokens != null)) &&
      <div className="h-52">
        <p className="text-xs text-muted-foreground">{ru?'Награда на проверке по мере расхода токенов':'Validation reward by generated tokens'}</p>
        <ResponsiveContainer width="100%" height="90%">
          <LineChart>
            <XAxis type="number" domain={['dataMin','dataMax']} dataKey="training_tokens" allowDecimals={false}/>
            <YAxis domain={['auto','auto']} width={52}/><Tooltip shared={false}/>
            <Line data={a.history} dataKey="reward" stroke="#d73535" name="A" isAnimationActive={false}/>
            <Line data={b.history} dataKey="reward" stroke="#338783" name="B" isAnimationActive={false}/>
          </LineChart>
        </ResponsiveContainer>
      </div>}
  </div>
}

export function PolicyComparison({runs}: {runs:TrainingRun[]}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const [left,setLeft] = useState('')
  const [right,setRight] = useState('')
  const eligible = runs.filter(r=>['grpo','vlm_grpo'].includes(r.stage) && r.status==='completed' && r.config?.val_data_path)
  const options = eligible.map(r=>({value:r.run_id,label:
    `${r.config.grpo_algorithm?.toUpperCase() ?? 'GRPO'} · ${r.experiment_name || r.run_id} · ${r.run_id.slice(-6)}`}))
  const a = useReport(left)
  const b = useReport(right)
  if (eligible.length < 2) return null
  return <details className="space-y-3 rounded-xl border bg-card p-4 text-sm">
    <summary className="cursor-pointer font-semibold">{ru?'Сравнить два запуска посттренинга':'Compare two post-training runs'}</summary>
    <div className="grid gap-3 md:grid-cols-2">
      {(['A','B'] as const).map(key=><label key={key} className="min-w-0">
        {key}
        <Select aria-label={`Run ${key}`} value={key==='A'?left:right}
          placeholder={ru?'Выберите запуск':'Select a run'}
          options={options.filter(o=>o.value!==(key==='A'?right:left))}
          onChange={event=>(key==='A'?setLeft:setRight)(event.target.value)}/>
      </label>)}
    </div>
    {left && right && (a.isError || b.isError ? <p role="alert">{ru?'Не удалось загрузить метрики':'Could not load metrics'}</p>
      : a.isPending || b.isPending ? <p>{ru?'Загружаем метрики…':'Loading metrics…'}</p>
      : a.data?.history?.length && b.data?.history?.length ? <ComparisonResults a={a.data} b={b.data}/>
      : <p>{ru?'Нет результатов проверки':'No validation history'}</p>)}
  </details>
}
