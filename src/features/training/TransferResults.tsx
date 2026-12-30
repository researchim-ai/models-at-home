import type { TransferCase, TransferReport } from '@/api/types'
import { useCopy } from '@/components/lab/Common'

type Pair = TransferReport['pairs'][number]

function totals(pairs: Pair[]) {
  return {
    before: pairs.filter(p => p.before.passed).length,
    after: pairs.filter(p => p.after.passed).length,
    gained: pairs.filter(p => !p.before.passed && p.after.passed).length,
    lost: pairs.filter(p => p.before.passed && !p.after.passed).length,
  }
}

function FailureSummary({ pairs }: Pick<TransferReport, 'pairs'>) {
  const l = useCopy()
  const failures = pairs.filter(p => !p.after.passed).map(p => p.after)
  if (!failures.length) return null
  const unanswered = failures.filter(item => !item.answered).length
  const actions = failures.filter(item => item.answered && !item.eligible).length
  const answer = failures.length - unanswered - actions
  const reasons = [
    {label:l('Нет ответа','No answer'), count:unanswered, tip:l(
      'Проверьте, остались ли у модели ходы и токены для ответа после последней команды.',
      'Check whether the model has a turn and enough tokens left after its last command.')},
    {label:l('Не выполнены действия','Required actions missing'), count:actions, tip:l(
      'Сравните порядок вызовов с условием. Если модель добавляет текст после команды, попробуйте обучить её на эталонных диалогах SFT.',
      'Check the order of tool calls. If the model adds text after a command, try SFT on reference dialogues.')},
    {label:l('Неверный ответ','Incorrect answer'), count:answer, tip:l(
      'Проверьте формат ответа. Exact Match ожидает только результат без пояснений.',
      'Check the final format. Exact Match expects just the result without an explanation.')},
  ].filter(reason=>reason.count).sort((a,b)=>b.count-a.count)
  return <div className="space-y-2 bg-muted/50 p-3 rounded-md text-xs">
    <strong>{l('Ошибки после обучения','Errors after training')}</strong>
    <ul className="space-y-1">
      {reasons.map(reason=><li key={reason.label} className="flex items-center justify-between gap-3">
        <span>{reason.label}</span>
        <span>{reason.count} / {failures.length}</span>
      </li>)}
    </ul>
    <p className="text-muted-foreground">{reasons[0].tip}</p>
  </div>
}

function Outcome({ result }: { result: TransferCase }) {
  const l = useCopy()
  const label = result.passed ? l('Решено', 'Solved')
    : !result.answered ? l('Нет ответа', 'No answer')
    : !result.eligible ? l('Не выполнены действия', 'Required actions missing')
    : l('Неверный ответ', 'Incorrect answer')
  return <div>
    <p>{label} · {result.tokens} {l('ток.', 'tokens')}</p>
    <code className="text-muted-foreground break-words">{result.tools.join(' ') || '—'}</code>
  </div>
}

export function TransferResults({ report }: { report: TransferReport }) {
  const l = useCopy()
  const names: Record<string, string> = {
    catalog: l('Поиск и расчёт', 'Search and calculate'),
    access: l('Доступ по ключу', 'Gate access'),
    index: l('Вычисление индекса', 'Compute index'),
  }
  const { pairs } = report
  const summary = totals(pairs)
  const families = [...new Set(pairs.map(p => p.task))]
  return <section className="rounded-lg border p-3 space-y-3 tabular-nums">
    <div className="flex flex-wrap justify-between gap-2">
      <h4 className="font-semibold">{l('Перенос навыка', 'Skill transfer')}</h4>
      <span className="text-xs text-muted-foreground">{report.version} · {l('шаг', 'step')} {report.step}</span>
    </div>
    <p>{l('До обучения', 'Before training')} <strong>{summary.before}/{pairs.length}</strong>
      {' · '}{l('После', 'After')} <strong>{summary.after}/{pairs.length}</strong></p>
    <p className="text-xs">{l('Новых решений', 'Newly solved')} {summary.gained}
      {' · '}{l('Перестала решать', 'Regressions')} {summary.lost}</p>
    <p className="text-xs text-muted-foreground">{l(
      'Одинаковые задачи без примеров решения. Проверяются итоговые веса, независимо от выбора лучшего шага по валидации.',
      'Same cases without demonstrations. Final weights are tested independently of validation checkpoint selection.'
    )}</p>
    <FailureSummary pairs={pairs}/>
    {families.map(task => {
      const group = pairs.filter(p => p.task === task)
      const stat = totals(group)
      return <details key={task} className="border-t pt-2 text-xs">
        <summary className="cursor-pointer font-medium">
          {names[task] ?? task} · {l('до', 'before')} {stat.before}/{group.length}
          {' · '}{l('после', 'after')} {stat.after}/{group.length}
        </summary>
        <p className="my-2 text-muted-foreground">{l(
          'Слева до обучения, справа после. Знак + означает успешный вызов инструмента, − означает ошибку.',
          'Before on the left, after on the right. + means the tool succeeded, − means it failed.'
        )}</p>
        <ol className="divide-y">
          {group.map((p, i) => <li key={i} className="grid grid-cols-[auto_1fr_1fr] gap-3 py-2">
            <span>#{i+1}</span><Outcome result={p.before}/><Outcome result={p.after}/>
          </li>)}
        </ol>
      </details>
    })}
  </section>
}
