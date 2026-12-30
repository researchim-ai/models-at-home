import { TransferResults } from './TransferResults'
import { ValidationComparison } from './ValidationComparison'
import { useTranslation } from 'react-i18next'
import { LineChart, Line, XAxis, YAxis, ResponsiveContainer, Tooltip } from 'recharts'
import { Input } from '@/components/ui/input'
import { useDatasets } from '@/api/hooks'
import type { MetricsSnapshot, RewardTerms } from '@/api/types'

export type EvaluationSettings = {
  val_data_path?: string
  policy_curriculum?: boolean
  policy_record_observations?: boolean
  policy_turns?: number
  policy_auto_scoring?: boolean
  policy_deterministic?: boolean
  policy_token_budget?: number
  policy_save_best?: boolean
  policy_patience?: number
  policy_min_delta?: number
  policy_eval_limit?: number
  policy_eval_threshold?: number
  eval_steps?: number
}

export function EvaluationFields({settings, change, ngu, trainingPath}: {
  settings: EvaluationSettings; change: (patch: EvaluationSettings) => void; ngu: boolean; trainingPath: string
}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const {data} = useDatasets()
  const path = settings.val_data_path ?? ''
  const number = (key: 'policy_patience' | 'policy_min_delta' | 'policy_token_budget' | 'policy_eval_limit' | 'eval_steps' | 'policy_eval_threshold', label: string,
    fallback: number, min?: number, max?: number) => <label className="block space-y-1">
    <span>{label}</span>
    <Input aria-label={label} type="number" min={min} max={max} step={key === 'policy_min_delta' || min === undefined ? 'any' : 1}
      value={settings[key] ?? fallback} onChange={event => {
        if (Number.isFinite(event.target.valueAsNumber)) change({[key]:event.target.valueAsNumber})
      }}/>
  </label>
  return <section className="space-y-2 rounded-lg border bg-muted/20 p-3 text-xs">
    {settings.policy_deterministic ? <p>{ru
      ? 'Для воспроизводимости используются PyTorch SDPA и фиксированный размер батча оценки. Автоподбор по VRAM приостановлен.'
      : 'Strict mode uses PyTorch SDPA and a fixed scoring batch. VRAM auto scoring is paused.'}</p>
      : <label className="flex items-start gap-2">
      <input type="checkbox" checked={!!settings.policy_auto_scoring} onChange={e=>change({policy_auto_scoring:e.target.checked})}/>
      {ru?'Автоподбор по VRAM. На CUDA заменяет ручной размер батча оценки, от 1 до 4 ответов одной длины.':'Auto scoring by free VRAM. Overrides manual scoring on CUDA for 1–4 equal-length responses.'}
    </label>}
    {number('policy_token_budget', ru?'Лимит токенов на весь запуск':'Run token budget', 0, 0, 1e12)}
    <p className="text-muted-foreground">{ru?'0 — без ограничения. Включает повторы, исключает проверку.':'0 means unlimited. Includes retries, excludes evaluation.'}</p>
    <label className="block space-y-1">
      <strong>{ru?'Проверка на отдельных данных':'Held-out evaluation'}</strong>
      <Input aria-label="Validation JSONL" placeholder={ru?'Путь к validation.jsonl · необязательно':'Optional validation.jsonl'}
        list="policy-validation-data" value={path} onChange={event => change({val_data_path:event.target.value, ...(!event.target.value && {policy_save_best:false,policy_patience:0})})}/>
      <datalist id="policy-validation-data">
        {data?.datasets?.filter(d => d.path !== trainingPath).map(d => <option key={d.path} value={d.path}>{d.name}</option>)}
      </datalist>
    </label>
    {path && <>
      {path === trainingPath && <p role="alert" className="text-destructive">{ru?'Выберите другой файл для проверки.':'Choose a separate validation file.'}</p>}
      <div className="grid grid-cols-2 gap-2">
        {number('policy_eval_limit', ru?'Первые N строк':'First N rows', 16, 1, 512)}
        {number('eval_steps', ru?'Каждые N шагов':'Every N steps', 0, 0)}
      </div>
      <label className="flex items-center gap-2">
        <input type="checkbox" checked={!!settings.policy_save_best} onChange={event=>change({policy_save_best:event.target.checked})}/>
        {ru?'Сохранять лучшие веса':'Save best weights'}
      </label>
      {settings.policy_save_best && <p className="text-muted-foreground">{ru
        ? 'Исходная модель и каждое улучшение сохраняются отдельно. Проверьте свободное место.'
        : 'The baseline and each improvement are saved separately. Check free disk space.'}</p>}
      {number('policy_patience',ru?'Остановка после N проверок без улучшения':'Stop after N checks without improvement',0,0,10000)}
      {!!settings.policy_patience && <>
        {!settings.eval_steps && <p role="alert" className="text-destructive">{ru?'Укажите интервал проверки больше нуля.':'Use a positive evaluation interval.'}</p>}
        {number('policy_min_delta',ru?'Минимальный прирост награды':'Minimum reward gain',0,0)}
      </>}
      {ngu ? <p>{ru?'Порог успеха берётся из настроек NGU.':'Uses the NGU success threshold.'}</p>
        : number('policy_eval_threshold',ru?'Порог награды для проверки':'Validation reward threshold',.5)}
      <p className="leading-relaxed text-muted-foreground">{ru
        ? 'Один ответ на задачу без случайного выбора и повторов. При интервале 0 сравниваем начало и конец обучения. Проверка добавляет время генерации.'
        : 'One greedy answer per task, without retries. Set the interval to 0 for start and finish only. Evaluation adds generation time.'}</p>
    </>}
  </section>
}

function Terms({terms, validation, ru}: {terms:RewardTerms; validation:boolean; ru:boolean}) {
  const rows = Object.entries(terms)
  const total = rows.reduce((sum,[,t])=>sum+t.absolute,0)
  return <details>
    <summary className="cursor-pointer font-medium">{validation
      ? (ru?'Состав награды · последняя проверка':'Reward breakdown · latest evaluation')
      : (ru?'Состав награды · обучение':'Reward breakdown · training')}</summary>
    <div className="mt-2 space-y-2 text-xs">
      {rows.map(([name,t])=>{
        const share = total ? 100*t.absolute/total : 0
        return <div key={name}>
          <div className="flex justify-between gap-2 tabular-nums">
            <span>{name}</span><span>{t.mean.toFixed(3)} · {share.toFixed(1)}% · {t.nonzero}/{t.n}</span>
          </div>
          <div className="mt-1 h-1 rounded bg-muted"><div className="h-full rounded bg-primary" style={{width:share+'%'}}/></div>
        </div>
      })}
      <p className="text-muted-foreground">{ru?'Средний вклад с весом · доля по модулю · ненулевые оценки.':'Mean weighted contribution · absolute share · nonzero scores.'}</p>
      {rows.length > 1 && total > 0 && rows.some(([,t])=>t.absolute/total>.9) &&
        <p className="text-warning">{ru?'Один компонент даёт более 90% сигнала. Проверьте веса и примеры ответов.':'One term contributes over 90%. Review weights and sample outputs.'}</p>}
    </div>
  </details>
}

export function PolicyReport({metrics}: {metrics?: MetricsSnapshot | null}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const stats = metrics?.policy_stats
  if (!stats && !metrics?.policy_evaluating && !metrics?.policy_transfer_phase) return null
  const history = stats?.history ?? []
  const latest = history.at(-1)
  const best = stats?.best
  const percentage = (n: number, total: number) => (100*n/total).toFixed(1)+'%'
  return <section className="space-y-3 rounded-lg border bg-card p-4 text-sm">
    {metrics?.policy_transfer_phase && <p role="status">{metrics.policy_transfer_phase === 'baseline'
      ? (ru ? 'Проверяем перенос навыка до обучения…' : 'Testing transfer before training…')
      : (ru ? 'Проверяем перенос навыка после обучения…' : 'Testing transfer after training…')}
      {metrics.policy_transfer_total != null && <> · {metrics.policy_transfer_done ?? 0}/{metrics.policy_transfer_total}</>}
    </p>}
    {stats?.transfer && <TransferResults report={stats.transfer}/>}
    {metrics?.policy_correction && <p>{ru?'Отставание политики':'Policy lag'} {metrics.policy_correction.lag} · {ru?'средний вес':'mean weight'} {metrics.policy_correction.mean.toFixed(3)} · {ru?'ограничено':'capped'} {(100*metrics.policy_correction.clipped).toFixed(1)}%</p>}
    {metrics?.policy_autotune && <p>{ru?'Автоподбор · ответов за проход':'Auto scoring · responses per pass'} {metrics.policy_autotune.last_batch} · {ru?'свободно':'free'} {metrics.policy_autotune.free_mib} MiB · OOM × {metrics.policy_autotune.retries}</p>}
    {metrics?.stop_reason === 'early_stopping' && <p role="status">{ru?'Ранняя остановка. Проверок без улучшения':'Early stop. Checks without improvement'} · {stats?.stalled}</p>}
    {metrics?.stop_reason === 'token_budget' && <p role="status">{ru?'Бюджет генерации исчерпан':'Generation budget exhausted'}</p>}
    {stats?.episodes!=null && <p>{ru?'Цель достигнута и дан ответ':'Goal reached with an answer'} · {stats.goals} / {stats.episodes}</p>}
    {stats?.tools && Object.entries(stats.tools).map(([name,value])=>
      <p key={name}>{name} · {ru?'успешные вызовы':'successful calls'} {value.hits} / {value.calls}</p>)}
    {!stats?.tools && stats?.lookups != null && <p>{ru?'LOOKUP · найдено ключей':'LOOKUP · keys found'} {stats.hits ?? 0} / {stats.lookups}</p>}
    {stats?.practice && <p>{ru?'Повторных попыток после ошибок':'Retries after mistakes'} · {stats.practice.draws}</p>}
    {!!stats?.rounds?.length && <details className="rounded-lg border p-3 text-xs">
      <summary className="cursor-pointer font-medium">{ru?'Обновления тренировочных задач':'Training task refreshes'} · {stats.rounds.length}</summary>
      <p className="my-2 text-muted-foreground">{ru?'Прибавка к приоритету по ошибкам предыдущего раунда. Проверочные задачи остаются прежними.':'Priority bonus from training errors in the previous round. Validation tasks stay fixed.'}</p>
      <ol className="divide-y">{stats.rounds.map(r=><li className="py-2 space-y-1" key={r.step}>
        <strong>{ru?'Шаг':'Step'} {r.step} · {r.count} {ru?'задач':'tasks'} · seed {r.seed}</strong>
        {r.hide_count != null && <p>{ru?'Без примера решения':'Without a demonstration'} · {r.hide_count}/{r.count}</p>}
        {r.replay && <p>{ru?'Задач для повторной попытки':'Tasks scheduled for retry'} · {Object.keys(r.replay).length}</p>}
        <p className="font-mono break-words">{Object.entries(r.boost).map(([name,value])=>name+' +'+value.toFixed(3)).join(' · ')}</p>
      </li>)}</ol>
    </details>}
    {stats?.curriculum && <div className="overflow-auto">
      <table className="w-full text-left tabular-nums text-xs">
        <caption className="text-left font-medium py-2">{ru?'Адаптивная выборка · обучение':'Adaptive sampling · training'}</caption>
        <thead><tr><th>{ru?'Задача':'Task'}</th><th>{ru?'Успехи':'Passed'}</th>
          <th>{ru?'Группы с разными наградами':'Mixed reward groups'}</th><th>EMA</th></tr></thead>
        <tbody>{Object.entries(stats.curriculum).map(([name,s])=><tr key={name} className="border-t">
          <td className="py-2">{name}</td><td>{s.passed} / {s.responses}</td>
          <td className={s.groups && !s.mixed ? 'text-amber-700 dark:text-amber-300':''}>{s.mixed} / {s.groups}</td>
          <td>{s.groups ? Math.round(100*s.ema)+'%' : '—'}</td>
        </tr>)}</tbody>
      </table>
      <p className="text-xs text-muted-foreground">{ru?'Если все награды в группе равны, GRPO не получает сигнала о предпочтении. EMA показывает сглаженную долю успехов.':'Tied rewards give GRPO no preference signal. EMA tracks the smoothed success rate.'}</p>
    </div>}
    {stats?.best_path && <label className="block text-xs">{ru?'Лучшие веса':'Best weights'}<Input readOnly value={stats.best_path}/></label>}
    {stats?.train_terms && <Terms terms={stats.train_terms} validation={false} ru={ru}/>}
    {stats?.eval_terms && <Terms terms={stats.eval_terms} validation ru={ru}/>}
    {metrics?.policy_evaluating && <p role="status">{ru?'Проверяем модель на шаге':'Evaluating step'} {metrics.policy_eval_step}</p>}
    {latest && <>
      <h3 className="font-semibold">{ru?'Проверка без повторов':'Single-answer evaluation'} · {ru?'шаг':'step'} {latest.step}</h3>
      <dl className="grid grid-cols-2 gap-3 tabular-nums lg:grid-cols-4">
        <div><dt>{ru?'Средняя награда':'Mean reward'}</dt><dd className="font-semibold">{latest.reward.toFixed(3)}</dd></div>
        <div><dt>{ru?'Изменение с начала':'Change from start'}</dt><dd>{(latest.reward-history[0].reward).toFixed(3)}</dd></div>
        <div><dt>{ru?'Награда ≥':'Reward ≥'} {latest.threshold}</dt><dd>{latest.passed} / {latest.count}</dd></div>
        {best && <div><dt>{ru?'Лучшая награда':'Best reward'}</dt><dd>{best.reward.toFixed(3)} · {ru?'шаг':'step'} {best.step}</dd></div>}
      </dl>
      {latest.tasks && <div className="max-h-60 overflow-auto">
        <table className="w-full text-left tabular-nums text-xs">
          <thead><tr><th>{ru?'Задача':'Task'}</th><th>{ru?'Награда':'Reward'}</th><th>Δ</th><th>≥ {latest.threshold}</th></tr></thead>
          <tbody>{latest.tasks.map(task=>{
            const start = history[0].tasks?.find(t=>t.name===task.name)
            return <tr key={task.name} className="border-t border-border">
              <td className="break-all py-1">{task.name}</td><td>{task.reward.toFixed(3)}</td>
              <td>{start?(task.reward-start.reward).toFixed(3):'—'}</td><td>{task.passed} / {task.count}</td>
            </tr>
          })}</tbody>
        </table>
      </div>}
      {history.length > 1 && <ValidationComparison before={stats?.baseline_cases}
        after={stats?.latest_cases} threshold={latest.threshold}/>}
      {history.length > 1 && <div className="h-36">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={history}><XAxis dataKey="step" type="number" domain={['dataMin','dataMax']} allowDecimals={false}/>
            <YAxis width={48} domain={['auto','auto']}/><Tooltip/>
            <Line dataKey="reward" name={ru?'Награда на проверке':'Validation reward'} stroke="#d73535" strokeWidth={2} dot={history.length < 24} isAnimationActive={false}/>
          </LineChart>
        </ResponsiveContainer>
      </div>}
      <p className="text-xs text-muted-foreground">{ru?'Последняя проверка':'Latest evaluation'} · {latest.tokens} {ru?'токенов':'tokens'} · {latest.seconds.toFixed(1)} s</p>
    </>}
    {stats?.groups && stats.responses ? <>
      <h3 className="font-semibold">{ru?'Генерация для обучения':'Training generation'}</h3>
      <p className="text-xs tabular-nums">{stats.tokens}{stats.budget ? ' / '+stats.budget : ''} {ru?'токенов':'tokens'} · {stats.responses} {ru?'ответов':'responses'} · {percentage(stats.at_limit ?? 0, stats.responses)} {ru?'достигли лимита длины':'at length limit'}</p>
      <p className="text-xs text-muted-foreground">{percentage(stats.uniform ?? 0, stats.groups)} {ru
        ? 'групп с одинаковыми оценками за раунд. Если их много, проверьте функцию награды и разнообразие ответов.'
        : 'of generated groups had identical scores within a round. Check reward rules and response diversity if this stays high.'}</p>
    </> : null}
  </section>
}
