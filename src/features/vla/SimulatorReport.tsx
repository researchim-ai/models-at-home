import {useCopy} from '@/components/lab/Common'
import type {MetricsSnapshot} from '@/api/types'

export function SimulatorReport({metrics}:{metrics?:MetricsSnapshot|null}) {
  const l = useCopy()
  const history = metrics?.online_evaluation
  const group = metrics?.online_group_report
  if (!history?.length) return null
  const last = history[history.length-1]
  const best = group ? group.scores.indexOf(Math.max(...group.scores)) : -1
  const labels = [l('Влево','Left'),l('Вправо','Right'),l('Вверх','Up'),l('Вниз','Down')]
  const table = 'w-full text-left tabular-nums [&_th]:py-1 [&_td]:py-1 [&_tr]:border-b'
  return <section className="space-y-3 rounded-lg border bg-muted/20 p-4 text-xs">
    <div className="flex flex-wrap items-baseline justify-between gap-2">
      <strong className="text-sm">{l('Симулятор · контрольные эпизоды','Simulator · evaluation episodes')}</strong>
      <span className="font-semibold tabular-nums">{l('Успех','Success')} {(100*last.success).toFixed(1)}% · {last.count} {l('стартов','starts')}</span>
    </div>
    <p className="text-muted-foreground">{l(
      'Первая строка показывает результат до GRPO. На каждом замере повторяются те же старты. Выбор действий детерминирован.',
      'The first row is the baseline before GRPO. Each evaluation repeats the same starts with deterministic actions.',
    )}</p>
    <div className="max-h-44 overflow-auto"><table className={table}>
      <thead className="sticky top-0 bg-card"><tr><th>{l('Шаг','Step')}</th><th>{l('Успехи','Successes')}</th>
        <th>{l('Средняя награда среды','Mean environment return')}</th></tr></thead>
      <tbody>{history.map(row=><tr key={row.step}><td>{row.step}</td>
        <td>{Math.round(row.success*row.count)} / {row.count}</td><td>{row.mean_return.toFixed(3)}</td></tr>)}</tbody>
    </table></div>
    {group?.tied && <p role="status">{l('Все попытки оценены одинаково. Веса на этом шаге не менялись.',
      'All attempts tied. Weights stayed unchanged on this step.')}</p>}
    {group && <details className="space-y-2">
      <summary className="cursor-pointer font-medium">{l('Группа на шаге','Group at step')} {group.step} · seed {group.seed} · {l('успехов','successes')} {group.successes}/{group.returns.length}</summary>
      <p>{l('Для обучения к награде добавляем сокращение расстояния до цели. В контрольных эпизодах учитываем только награду среды.',
        'Training adds progress toward the goal to the return. Evaluation uses only the environment return.')}</p>
      <table className={table}><thead><tr><th>#</th><th>{l('Награда','Return')}</th><th>{l('Оценка','Score')}</th><th>Advantage</th></tr></thead>
        <tbody>{group.returns.map((value,i)=><tr key={i} className={i===best?'font-semibold':''}>
          <td>{i+1}</td><td>{value.toFixed(3)}</td><td>{group.scores[i].toFixed(3)}</td><td>{group.advantages[i].toFixed(3)}</td>
        </tr>)}</tbody>
      </table>
      <p>{l('Действия в попытке','Actions in attempt')} #{best+1}</p>
      <div className="max-h-48 overflow-auto"><table className={table}>
        <thead><tr><th>#</th><th>{l('Действие','Action')}</th><th>{l('Награда','Reward')}</th></tr></thead>
        <tbody>{group.trace.map(({action,reward},i)=><tr key={i}><td>{i+1}</td>
          <td>{Array.isArray(action)?action.map(value=>value.toFixed(3)).join(', '):labels[action]}</td>
          <td>{reward.toFixed(3)}</td></tr>)}</tbody>
      </table></div>
    </details>}
  </section>
}
