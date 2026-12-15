import { useTranslation } from 'react-i18next'
import { Slider } from '@/components/ui/slider'
import { Input } from '@/components/ui/input'
import type { MetricsSnapshot } from '@/api/types'

import { nguDefaults, type NGUSettings } from './ngu'

export function NGUPanel({ settings, change, groupSize, maxTokens }: {
  groupSize: number; maxTokens: number
  settings: NGUSettings; change: (patch: NGUSettings) => void
}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const budget = settings.ngu_token_budget ?? nguDefaults.ngu_token_budget
  const probability = settings.ngu_continue_prob ?? nguDefaults.ngu_continue_prob
  const rounds = probability === 0 ? 1 : settings.ngu_max_rounds ?? nguDefaults.ngu_max_rounds
  const firstLimit = Math.min(maxTokens, Math.floor(budget / Math.max(1, groupSize)))
  const field = (key: keyof NGUSettings, label: string, min?: number, max?: number) =>
    <label className="block space-y-1">
      <span>{label}</span>
      <Input type="number" aria-label={label} min={min} max={max} step={key === 'ngu_threshold' ? 'any' : 1}
        value={settings[key] ?? nguDefaults[key]} onChange={event => {
          const value = event.target.valueAsNumber
          if (Number.isFinite(value)) change({[key]: value})
        }}/>
    </label>
  return <section className="rounded-lg border border-border bg-muted/30 p-3 space-y-3 text-xs">
    <strong>{ru ? 'Повторные попытки' : 'Adaptive sampling'}</strong>
    <div className="grid grid-cols-2 gap-3">
      {field('ngu_threshold', ru ? 'Порог успеха' : 'Success threshold')}
      {field('ngu_max_rounds', ru ? 'Раундов на задачу' : 'Rounds per task', 1, 64)}
      {field('ngu_token_budget', ru ? 'Токенов на задачу' : 'Tokens per task', 2, 262144)}
      {field('ngu_max_age', ru ? 'Окно в шагах' : 'Window in steps', 1, 16)}
    </div>
    <Slider label={ru ? 'Вероятность повтора' : 'Retry probability'} min={0} max={1} step={.01}
      value={probability} formatValue={v => Math.round(v * 100) + '%'}
      onValueChange={ngu_continue_prob => change({ngu_continue_prob})}/>
    {groupSize >= 2 && firstLimit > 0
      ? <p className="rounded-md bg-muted px-2 py-2 tabular-nums">{ru
        ? `Первый раунд · ${groupSize} ответов до ${firstLimit} токенов каждый. За все раунды до ${Math.min(budget, rounds * groupSize * maxTokens)} токенов на задачу.`
        : `First round · ${groupSize} responses of up to ${firstLimit} tokens each. Up to ${Math.min(budget, rounds * groupSize * maxTokens)} tokens per task across all rounds.`}</p>
      : <p role="alert" className="text-destructive">{ru
        ? 'Нужны хотя бы два ответа и один токен на каждый ответ.'
        : 'Allow at least two responses and one token per response.'}</p>}
    <p className="leading-relaxed text-muted-foreground">{ru
      ? 'Один раунд генерирует группу ответов. Если хотя бы одна награда достигла порога, повторы заканчиваются. Выберите порог по шкале вашей итоговой награды.'
      : 'One round generates a group. Retries stop when any score reaches the threshold. Match it to the scale of your final reward.'}</p>
    <details>
      <summary className="cursor-pointer">{ru ? 'Как расходуется бюджет?' : 'How does the budget work?'}</summary>
      <p className="mt-2 leading-relaxed">{ru
        ? 'Лимит токенов делится между всеми ответами и раундами задачи. Окно 4 сохраняет для градиента текущий шаг и три предыдущих. Более ранние ошибки учитываются только при расчёте преимущества. Для обновления нужны и успех, и ошибка.'
        : 'Tokens are shared across responses and rounds. A window of 4 trains on the current and previous three steps. Older failures only affect the baseline. An update needs both successes and failures.'}</p>
    </details>
  </section>
}

export function NGUMetrics({ data }: { data?: MetricsSnapshot['ngu'] }) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  if (!data) return null
  const rows = [
    [ru ? 'Решено' : 'Solved', data.solved],
    [ru ? 'Из них с повторами' : 'Solved after retries', data.recovered],
    [ru ? 'Раундов повторно' : 'Retry rounds', data.retries],
    [ru ? 'В очереди' : 'Queued', data.waiting],
    [ru ? 'Исчерпали бюджет' : 'Budget exhausted', data.exhausted],
    [ru ? 'Устаревших ответов' : 'Expired responses', data.expired],
    [ru ? 'Остановлено по вероятности' : 'Stopped by sampling', data.abandoned],
    [ru ? 'Без свежих ошибок' : 'No fresh failures', data.uniform],
    [ru ? 'Токенов' : 'Tokens', data.tokens],
    [ru ? 'Ответов в последней задаче' : 'Latest task responses', data.attempts],
  ] as const
  return <section className="rounded-lg border p-3 space-y-2">
    <strong className="text-sm">Never Give Up</strong>
    <dl className="grid grid-cols-2 lg:grid-cols-4 gap-3">
      {rows.map(([name, value]) => <div key={name}>
        <dt className="text-xs text-muted-foreground">{name}</dt>
        <dd className="font-medium tabular-nums">{value}</dd>
      </div>)}
    </dl>
  </section>
}
