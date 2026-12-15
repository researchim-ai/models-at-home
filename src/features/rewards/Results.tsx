import type { RewardReport, RewardSample } from '@/api/endpoints/pipelines'
import type { L, Rule } from './library'

const number = (v: number) => v.toFixed(3)
export function Results({ report, index, rules, l, samples, select }: {
  samples: RewardSample[]; select: (index: number) => void
  report: RewardReport; index: number; rules: Rule[]; l: L
}) {
  const values = report.rows.map(row => row.total)
  const low = Math.min(...values), high = Math.max(...values)
  const bins = Array.from({ length: 12 }, () => 0)
  for (const v of values) bins[high === low ? 5 : Math.min(11, Math.floor(12 * (v-low)/(high-low)))]++
  const current = report.rows[index]
  const max = Math.max(.001, ...current.parts.map(part => Math.abs(part.contribution)))
  const messages: Record<string, string> = {
    constant: l('Все ответы получили одинаковые баллы. В такой группе GRPO не увидит разницы.', 'All scores are equal. GRPO cannot distinguish answers in such a group.'),
    empty_best: l('Пустой ответ среди лучших. Проверьте штрафы и критерий правильности.', 'An empty answer ranks first. Review penalties and correctness.'),
    cancel: l('На одном из примеров награды и штрафы взаимно погашаются.', 'Rewards and penalties cancel on at least one sample.'),
    no_target: l('Нет положительной проверки содержания. Модель может получать баллы только за форму.', 'No positive content check. Formatting alone may earn credit.'),
  }
  return <section className="rl-report" aria-live="polite">
    <div className="rl-heading"><strong>{l('Пример','Sample')} {index+1}</strong>
      <span className="rl-total">{number(current.total)}</span></div>
    <div className="rl-part rl-muted"><span>{l('Компонент','Component')}</span><span>{l('Оценка','Raw')}</span><span/><span>{l('Вклад','Weighted')}</span></div>
    {current.parts.map(p => <div key={p.id} className="rl-part">
      <span>{rules.find(rule => rule.id === p.id)?.name ?? p.id}</span><span>{number(p.score)}</span>
      <div className="rl-bar"><i className={p.contribution < 0 ? 'rl-negative' : 'rl-positive'} style={{ width: Math.abs(p.contribution) / max * 50 + '%' }} /></div>
      <b className={p.contribution < 0 ? 'text-destructive' : ''}>{p.contribution > 0 ? '+' : ''}{number(p.contribution)}</b>
    </div>)}
    {values.length > 1 && <div className="rl-distribution">
      <div><strong>{l('Вся выборка','All samples')} · {values.length}</strong>
        <p>{l('Среднее','Mean')} {number(report.mean)} · σ {number(report.deviation)}</p></div>
      <div><div className="rl-bins" aria-label={l('Распределение наград','Score distribution')}>
        {bins.map((n,i) => <i key={i} title={String(n)} style={{height: (n/Math.max(...bins))*100+'%'}}/>)}
      </div><div className="rl-heading rl-muted"><span>{number(low)}</span><span>{number(high)}</span></div></div>
    </div>}
    {report.warnings.map(code => <p key={code} className="rl-warning">{messages[code] ?? code}</p>)}
    {values.length > 1 && <div className="rl-ranking">
      <strong>{l('Ответы по убыванию награды', 'Answers by score')}</strong>
      {values.map((score,i) => ({score,i})).sort((a,b) => b.score-a.score).map(({score,i}) =>
        <button key={i} type="button" aria-pressed={i === index} onClick={() => select(i)}>
          <span>#{i+1}</span><span>{samples[i].answer.trim() || l('Пустой ответ','Empty answer')}</span>
          <b className={score < 0 ? 'text-destructive' : ''}>{number(score)}</b>
        </button>)}
    </div>}
  </section>
}
