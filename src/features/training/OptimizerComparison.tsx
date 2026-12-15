import { useTranslation } from 'react-i18next'
import type { TrainingRun } from '@/api/types'

export function OptimizerComparison({ runs }: { runs: TrainingRun[] }) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const groups = new Map<string, TrainingRun[]>()
  for (const run of runs) {
    if (run.status !== 'completed' || !run.optimizer_stats || !run.current_step) continue
    const key = run.optimizer_stats.group + '/' + run.current_step
    const rows = groups.get(key) ?? []
    rows.push(run)
    groups.set(key, rows)
  }
  const matches = [...groups.values()].filter(rows => new Set(rows.map(r => r.config.optimizer)).size > 1)
  if (!matches.length) return null
  return <details className="rounded-lg border p-4 text-sm">
    <summary className="cursor-pointer font-semibold">{ru ? 'Сравнение оптимизаторов' : 'Compare optimizers'}</summary>
    <p className="mt-2 text-xs text-muted-foreground">{ru
      ? 'Совпадают настройки и число шагов. Файлы по тем же путям могли измениться. Пик учитывает выделения PyTorch на GPU, время включает подготовку.'
      : 'Settings and step counts match. Files may have changed. Peak measures PyTorch GPU allocations. Time includes setup.'}</p>
    {matches.map(rows => {
      const first = rows[0]
      return <div key={first.run_id} className="mt-4 overflow-auto">
        <p className="mb-2 break-all text-xs">{first.stage} · {first.config.model_path || first.model_type} · {first.config.dataset_path} · {first.current_step} {ru ? 'шагов' : 'steps'}</p>
        <table className="w-full text-left text-xs tabular-nums">
          <thead><tr>{[ru ? 'Оптимизатор' : 'Optimizer', ru ? 'Запуск' : 'Run', 'Loss', 'Val loss',
            ru ? 'Состояние, МиБ' : 'State MiB', ru ? 'Пик VRAM, МиБ' : 'Peak VRAM MiB', ru ? 'Секунды' : 'Seconds']
            .map(h => <th className="p-2" key={h}>{h}</th>)}</tr></thead>
          <tbody>{rows.map(({ run_id, config: c, optimizer_stats: m }) => <tr key={run_id} className="border-t">
            <td className="p-2">{c.optimizer}
              {c.optimizer === 'galore' && <div>r={c.galore_rank} · gap={c.galore_gap} · ×{c.galore_scale}</div>}
              {c.optimizer === 'muon' && <div>η={c.muon_lr} · {c.muon_adjust_lr_fn}</div>}
            </td>
            <td className="p-2 font-mono">{run_id}</td>
            {[m?.loss, m?.validation, m?.state, m?.peak, m?.elapsed].map((v, i) =>
              <td className="p-2" key={i}>{v?.toFixed(i < 2 ? 4 : 2) ?? '—'}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    })}
  </details>
}
