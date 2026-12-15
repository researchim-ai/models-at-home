import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Timer } from 'lucide-react'
import type { TrainingPhase, TrainingProfile } from '@/api/types'
import { Button } from '@/components/ui/button'

const phases: [TrainingPhase, string, string][] = [
  ['prepare', 'Подготовка', 'Preparation'],
  ['generate', 'Генерация', 'Generation'],
  ['reward', 'Декодирование и награда', 'Decoding and reward'],
  ['score', 'Оценка ответов', 'Policy and reference'],
  ['gradients', 'Прямой проход и градиенты', 'Forward and backward'],
  ['optimizer', 'Оптимизатор', 'Optimizer'],
]

export function TrainingProfiler({ profile, showLimit = true }: { profile?: TrainingProfile; showLimit?: boolean }) {
  const { i18n } = useTranslation()
  const [view, setView] = useState<'last' | 'mean'>('mean')
  const ru = i18n.language.startsWith('ru')
  const summary = profile?.[view]
  if (!profile || !summary?.phases_ms) return null

  const rows = phases.map(([key, russian, english]) => ({
    key, label: ru ? russian : english, ms: summary.phases_ms[key] ?? 0,
  })).filter(row => Number.isFinite(row.ms) && row.ms > 0)
  if (!rows.length) return null
  const total = rows.reduce((sum, row) => sum + row.ms, 0)
  const longest = Math.max(...rows.map(row => row.ms))
  const format = (ms: number) => ms >= 1000
    ? `${(ms / 1000).toFixed(2)} ${ru ? 'с' : 's'}`
    : `${ms < 0.1 ? '<0.1' : ms.toFixed(1)} ${ru ? 'мс' : 'ms'}`
  const title = ru ? 'Время на шаг' : 'Step timing'

  return (
    <section aria-label={title} className="space-y-3 rounded-xl border border-border bg-card p-4 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="flex items-center gap-2 text-sm font-semibold">
          <Timer className="size-4 text-muted-foreground" aria-hidden />{title}
          <span className="font-mono">{format(total)}</span>
        </h3>
        <div className="flex rounded-lg bg-muted p-0.5">
          {(['mean', 'last'] as const).map(mode => (
            <Button key={mode} type="button" size="sm" variant="ghost" aria-pressed={mode === view}
              className="h-7 px-2 aria-pressed:bg-background aria-pressed:shadow-sm"
              onClick={() => setView(mode)}>
              {mode === 'mean' ? `${ru ? 'Среднее' : 'Average'} · ${profile.steps}` : ru ? 'Последний шаг' : 'Last step'}
            </Button>
          ))}
        </div>
      </div>
      <ul className="space-y-2">
        {rows.map(({ key, label, ms }) => (
          <li key={key} className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-x-3 gap-y-1 tabular-nums sm:grid-cols-[11rem_1fr_5rem_3rem]">
            <span className={ms === longest ? 'font-semibold' : 'text-muted-foreground'}>{label}</span>
            <div aria-hidden className="col-span-3 row-start-2 h-1.5 overflow-hidden rounded-full bg-muted sm:col-span-1 sm:row-auto">
              <div className={ms === longest ? 'h-full bg-primary' : 'h-full bg-muted-foreground/60'}
                style={{ width: `${100 * ms / total}%` }} />
            </div>
            <span className="text-right font-mono">{format(ms)}</span>
            <span className="text-right text-muted-foreground">{Math.round(100 * ms / total)}%</span>
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap gap-x-4 gap-y-1 border-t border-border pt-3 tabular-nums">
        {summary.tokens_per_second != null && <span>{ru ? 'Генерация' : 'Generation'} · {summary.tokens_per_second.toFixed(1)} {ru ? 'ток/с' : 'tok/s'}</span>}
        {profile.peak_allocated_mib != null && <span>{ru ? 'Пик VRAM PyTorch' : 'Peak PyTorch VRAM'} · {(profile.peak_allocated_mib / 1024).toFixed(2)} GiB</span>}
        {showLimit && <span>{ru ? 'Лимит пакета оценки' : 'Scoring batch limit'} · {profile.scoring_limit}</span>}
      </div>
      <p className="text-muted-foreground">
        {ru ? 'С начала текущего запуска. Сохранение чекпойнтов не учитывается.' : 'Since this session started. Checkpoint writes are excluded.'}
      </p>
    </section>
  )
}
