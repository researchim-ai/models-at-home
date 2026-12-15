import { CalibrationPanel } from './CalibrationPanel'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useTranslation } from 'react-i18next'
import { ChevronLeft, ChevronRight, FlaskConical, Maximize2, Minimize2, Plus, Save, Trash2, Upload, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { api } from '@/api/client'
import type { RewardOption, RewardRecipe, RewardReport, RewardSample, RewardTerm, SecondaryReward } from '@/api/endpoints/pipelines'
import { library, newTerm, readSamples, sampleSet } from './library'
import { Results } from './Results'
import './rewardLab.css'

interface Props {
  localOnly?: boolean
  kind: 'llm' | 'vlm'
  choices: RewardOption[]
  primary: string
  secondary?: SecondaryReward
  recipe?: RewardRecipe
  close: () => void
  apply: (recipe: RewardRecipe) => void
}
type Preset = RewardRecipe & { name: string }
const blank = { answer: '', reference: '' }

export function RewardLab({ localOnly, kind, choices, primary, secondary, recipe, close, apply }: Props) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const l = (a: string, b: string) => ru ? a : b
  const rules = library(l, choices).filter(rule => !localOnly || !rule.external)
  const storage = 'mah.reward-lab.v1.' + kind
  const dialog = useRef<HTMLDialogElement>(null)
  const preview = useRef<HTMLElement>(null)
  const file = useRef<HTMLInputElement>(null)
  const [full, setFull] = useState(false)
  const [terms, setTerms] = useState<RewardTerm[]>(() => recipe?.terms ?? [
    { id: rules.some(r => r.id === primary) ? primary : 'exact_match', weight: (100 - (secondary?.percent ?? 0)) / 100 },
    ...(secondary ? [{ id: secondary.id, weight: secondary.percent / 100 }] : []),
  ])
  const defaults = [
    { reference: l('красный','red'), answer: l('красный','red') },
    { reference: l('красный','red'), answer: l('красный синий синий','red blue blue') },
    { reference: l('красный','red'), answer: l('синий','blue') },
  ]
  const [customSamples, setCustomSamples] = useState<RewardSample[]>()
  const samples = customSamples ?? sampleSet(terms) ?? defaults
  const [index, setIndex] = useState(0)
  const [result, setResult] = useState<{ key: string; report: RewardReport }>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [name, setName] = useState('')
  const [presets, setPresets] = useState<Preset[]>([])
  const [preset, setPreset] = useState('')
  const [discard, setDiscard] = useState(false)
  const [remove, setRemove] = useState(false)
  const [importInfo, setImportInfo] = useState('')
  const [neural,setNeural] = useState(recipe?.neural)
  const formula = {terms, ...(neural && {neural})}
  const initial = useRef(JSON.stringify(formula))
  const dirty = JSON.stringify(formula) !== initial.current
  const key = JSON.stringify({ formula, samples })
  const report = result?.key === key ? result.report : undefined
  const selected = samples[index]
  const external = terms.some(t => rules.find(r => r.id === t.id)?.external)
  const limit = external ? 8 : 64
  const valid = terms.length > 0 && terms.length <= 12 && terms.every(t =>
    Number.isFinite(t.weight) && t.weight !== 0 && Math.abs(t.weight) <= 10 &&
    rules.some(r => r.id === t.id && (r.param === undefined || t.param?.trim())))
  const builtins: Preset[] = [
    { name: l('Короткие ответы','Short answers'), terms: [{id:'exact_match',weight:.6},{id:'token_f1',weight:.4}] },
    { name: l('Точность и краткость','Accuracy & brevity'), terms: [{id:'token_f1',weight:1},{id:'length',weight:-.2,param:'32'},{id:'repetition',weight:-.15}] },
    { name: l('Вызов инструмента','Tool call'), terms: [{id:'tool',weight:.9},{id:'json',weight:.1}] },
  ]
  useEffect(() => {
    const node = dialog.current!
    node.showModal?.()
    if (!node.open) node.setAttribute('open', '')
    try {
      const data = JSON.parse(localStorage.getItem(storage) ?? '[]')
      if (!Array.isArray(data) || !data.every(p => typeof p?.name === 'string' && Array.isArray(p.terms)
        && p.terms.every((t: RewardTerm) => typeof t?.id === 'string' && Number.isFinite(t.weight)
          && (t.param === undefined || typeof t.param === 'string')))) throw Error()
      setPresets(data)
    } catch { setError(ru ? 'Не удалось прочитать формулы.' : 'Unable to read saved formulas.') }
    return () => node.close?.()
  }, [storage, ru])

  function change(next: RewardTerm[], head?:RewardRecipe['neural']) {
    setNeural(head)
    if (!customSamples) setIndex(0)
    setTerms(next)
    setError('')
    setPreset('')
    setRemove(false)
    setDiscard(false)
  }
  function update(id: string, patch: Partial<RewardTerm>) {
    change(terms.map(t => t.id === id ? { ...t, ...patch } : t))
  }
  function examples(next: RewardSample[], at: number) {
    setCustomSamples(next)
    setIndex(at)
    setError('')
    setImportInfo('')
  }
  function editSample(patch: Partial<RewardSample>) {
    examples(samples.map((sample,i) => i === index ? {...sample,...patch} : sample), index)
  }
  function exit() {
    if (dirty && !discard) { setError(''); setDiscard(true) }
    else close()
  }
  function save(deleting = false) {
    const label = name.trim()
    if (!deleting && presets.some(p => p.name === label)) {
      setError(l('Это имя уже занято.', 'That name is taken.'))
      return
    }
    const next = deleting ? presets.filter((_,i) => i !== Number(preset)-builtins.length)
      : [...presets, { name: label, ...formula }]
    try {
      localStorage.setItem(storage, JSON.stringify(next))
      setPresets(next)
      setPreset(deleting ? '' : String(builtins.length + presets.length))
      setRemove(false)
      setName('')
      setError('')
    } catch { setError(l('Не удалось сохранить формулы.', 'Could not save formulas.')) }
  }
  async function inspect() {
    setError('')
    setBusy(true)
    try { setResult({ key, report: await api.inspectRewards(kind, formula, samples) }) }
    catch (e) {
      const message = e instanceof Error ? e.message : String(e)
      try {
        const detail = JSON.parse(message)
        setError(detail[0]?.msg ?? message.slice(0, 200))
      } catch { setError(message.slice(0, 200)) }
    }
    finally { setBusy(false) }
  }
  async function load(input: File) {
    try {
      const text = await input.slice(0, 2_000_000).text()
      const complete = input.size > 2_000_000 ? text.slice(0, Math.max(0, text.lastIndexOf('\n'))) : text
      const rows = readSamples(complete).slice(0, limit)
      examples(rows, 0)
      setImportInfo(input.name + ' · ' + l('первые строки','first rows') + ' · ' + rows.length)
    } catch (e) { setError(l('Нужны строки JSONL с полями answer и reference. ', 'Expected JSONL rows with answer and reference. ') + String(e)) }
  }
  const presetsAll = [...builtins, ...presets]
  return createPortal(<dialog ref={dialog} className={'reward-lab' + (full ? ' rl-full' : '')}
    aria-labelledby="rl-title" onCancel={event => { event.preventDefault(); exit() }}>
    <header className="rl-header">
      <span className="rl-logo"><FlaskConical size={22}/></span>
      <div className="grow"><h2 id="rl-title">Reward Lab <span>{kind.toUpperCase()} · GRPO</span></h2>
        <p className="rl-muted">{l('Настройте формулу и сравните ответы до обучения.', 'Design a reward and compare answers before training.')}</p></div>
      <Button variant="ghost" size="icon" aria-label={l('Изменить размер','Resize')} onClick={() => setFull(!full)}>
        {full ? <Minimize2 size={17}/> : <Maximize2 size={17}/>}
      </Button>
      <Button variant="ghost" size="icon" aria-label={l('Закрыть','Close')} onClick={exit}><X size={19}/></Button>
    </header>
    <div className="rl-columns">
      <section className="rl-pane">
        <div className="rl-heading"><h3>{l('Формула награды','Reward formula')}</h3>
          <span className="rl-muted">{terms.length} / 12</span></div>
        <div className="rl-line">
          <Select aria-label={l('Готовые формулы','Formula presets')} value={preset}
            options={[{value:'',label:l('Выбрать готовую формулу','Choose a preset'),disabled:true},
            ...presetsAll.map((p,i) => ({ value:String(i),label:(i >= builtins.length ? '★ ' : '') + p.name }))]}
            onChange={event => { const i = event.target.value; change(presetsAll[Number(i)].terms,presetsAll[Number(i)].neural); setPreset(i) }}/>
          {Number(preset) >= builtins.length && <Button variant="ghost" size="sm" onClick={() => remove ? save(true) : setRemove(true)}
            aria-label={l('Удалить формулу','Remove preset')}>{remove ? l('Подтвердить','Confirm') : <Trash2 size={16}/>}</Button>}
        </div>
        {!recipe && ['math','format','custom'].includes(primary) && <p className="rl-warning">{l('Применение формулы заменит текущую награду.', 'Applying a formula replaces the current reward.')}</p>}
        {neural && <div className="rounded border p-2 text-xs">
          <strong>Neural RM · 68 → 16 → 1</strong>
          <p>{l('При изменении правил нейросеть отключится.','Editing rules will detach the learned head.')}</p>
          <Button size="sm" variant="outline" onClick={()=>change(terms)}>{l('Отключить','Detach')}</Button>
        </div>}
        {terms.map(term => {
          const rule = rules.find(r => r.id === term.id)
          const title = rule?.name ?? term.id
          return <div key={term.id} className="rl-rule">
            <div className="rl-line">
              <strong className="grow">{title}</strong>
              <Input type="number" step=".05" min="-10" max="10" aria-label={l('Вес','Weight')+' '+title}
                value={Number.isFinite(term.weight) ? term.weight : ''} className="rl-weight"
                onChange={e => update(term.id, { weight: e.target.valueAsNumber })}/>
              <Button variant="ghost" size="sm" aria-label={l('Убрать','Remove')+' '+title}
                onClick={() => change(terms.filter(t => t.id !== term.id))}><X size={15}/></Button>
            </div>
            <input type="range" min={-Math.max(1,Math.ceil(Math.abs(term.weight || 0)))} max={Math.max(1,Math.ceil(Math.abs(term.weight || 0)))}
              step=".01" aria-label={title+' ±'} value={term.weight || 0} className={term.weight < 0 ? 'rl-penalty' : ''}
              onChange={e => update(term.id, { weight: e.target.valueAsNumber })}/>
            <p className="rl-muted">{rule?.hint ?? l('Модуль недоступен','Module unavailable')}</p>
            {rule?.param !== undefined && <Input placeholder={rule.placeholder} aria-label={rule.placeholder} maxLength={160}
              value={term.param ?? ''} onChange={e => update(term.id,{param:e.target.value})}/>}
          </div>
        })}
        <Select aria-label={l('Добавить компонент','Add component')} value="" disabled={terms.length >= 12}
          options={[{ value:'', label:l('＋ Добавить компонент','＋ Add component'), disabled:true },
            ...rules.filter(r => !terms.some(t => t.id === r.id)).map(r => ({ value:r.id, label:r.name }))]}
          onChange={event => change([...terms, newTerm(rules.find(r => r.id === event.target.value)!)])}/>
        <p className="rl-muted">{l('Итог — сумма оценок с весами от −10 до 10. Отрицательные веса задают штрафы.','Raw scores are summed with weights from −10 to 10. Negative weights subtract points.')}</p>
        <div className="rl-line">
          <Input placeholder={l('Имя формулы','Formula name')} aria-label={l('Имя формулы','Formula name')}
            maxLength={60} value={name} onChange={e => setName(e.target.value)}/>
          <Button size="sm" variant="outline" disabled={!valid || !report || busy || !name.trim()} onClick={() => save()}><Save size={14}/>{l('Сохранить','Save')}</Button>
        </div>
      </section>
      <section ref={preview} className="rl-pane rl-preview">
        <div className="rl-heading"><h3>{l('Проверка на примерах','Test examples')}</h3>
          {customSamples && <Button variant="ghost" size="sm" onClick={() => {
            setCustomSamples(undefined); setIndex(0); setImportInfo(''); setError('')
          }}>{l('Вернуть примеры','Reset examples')}</Button>}
          <Button variant="outline" size="sm" onClick={() => file.current?.click()}><Upload size={14}/>JSONL</Button>
          <input type="file" accept=".jsonl,.ndjson" ref={file} hidden onChange={e => {
            const input = e.target.files?.[0]; e.target.value = ''; if (input) void load(input)
          }}/>
        </div>
        <p className="rl-muted">{importInfo || l('Редактируйте примеры или загрузите JSONL с полями answer и reference. Первые ', 'Edit examples or load JSONL with answer and reference. First ') + limit + l(' строк.',' rows.')}</p>
        <div className="rl-line">
          <Button variant="outline" size="sm" disabled={!index} aria-label={l('Назад','Previous')} onClick={() => setIndex(index-1)}><ChevronLeft size={15}/></Button>
          <Select aria-label={l('Пример','Example')} value={String(index)} options={samples.map((sample,i) => ({
            value:String(i), label:(i+1)+' · '+(report ? report.rows[i].total.toFixed(3)+' · ' : '')+(sample.answer.slice(0,32) || '—'),
          }))} onChange={e => setIndex(Number(e.target.value))}/>
          <Button variant="outline" size="sm" disabled={index === samples.length-1} aria-label={l('Далее','Next')} onClick={() => setIndex(index+1)}><ChevronRight size={15}/></Button>
          <Button variant="ghost" size="sm" disabled={samples.length >= limit} aria-label={l('Добавить пример','Add example')}
            onClick={() => examples([...samples, blank],samples.length)}><Plus size={16}/></Button>
          <Button variant="ghost" size="sm" disabled={samples.length === 1} aria-label={l('Удалить пример','Remove example')}
            onClick={() => examples(samples.filter((_,i) => i !== index),Math.max(0,index-1))}><Trash2 size={15}/></Button>
        </div>
        <label>{l('Эталон','Reference')}<textarea rows={2} maxLength={8192} value={selected.reference} onChange={e => editSample({reference:e.target.value})}/></label>
        <label>{l('Ответ модели','Model answer')}<textarea rows={3} maxLength={8192} value={selected.answer} onChange={e => editSample({answer:e.target.value})}/></label>
        {samples.length > limit && <Button variant="outline" onClick={() => examples(samples.slice(0,limit),0)}>
          {l('Оставить первые 8 примеров','Keep the first 8 examples')}</Button>}
        {external && <p className="rl-warning">{l('До 8 примеров. Тексты передаются локальным моделям через порт STUDIO_REWARD_PORT (по умолчанию 1234). Python выполняется только в Docker.', 'Up to 8 samples. Local models receive text via STUDIO_REWARD_PORT (default 1234). Python only runs in Docker.')}</p>}
        <Button className="w-full" disabled={busy || !valid || samples.length > limit} onClick={inspect}>
          {busy ? l('Считаем…','Scoring…') : l('Проверить все','Score all')+' · '+samples.length}
        </Button>
        <CalibrationPanel kind={kind} terms={terms} l={l} disabled={!valid||busy||external||terms.some(t=>t.id==='regex')} apply={change}/>
        {report ? <Results samples={samples} select={i => {
          setIndex(i)
          preview.current?.querySelector('textarea')?.scrollIntoView?.({block:'nearest'})
        }} report={report} index={index} rules={rules} l={l}/> :
          <p className="rl-empty">{l('Здесь появятся вклад каждого правила и разброс оценок.', 'See individual contributions and the spread of scores here.')}</p>}
      </section>
    </div>
    <footer className="rl-footer">
      <div className="grow">{error ? <p role="alert" className="text-destructive">{error}</p> :
        discard ? l('Закрыть без применения?', 'Close without applying?') :
        !valid ? l('Укажите параметры и ненулевые веса от −10 до 10.', 'Set parameters and nonzero weights from −10 to 10.') :
        !report ? l('Проверьте примеры, чтобы сохранить или применить формулу.', 'Score examples to save or apply this formula.') :
        l('Формула применяется к текущему эксперименту. Обучение не запустится.', 'Changes affect this experiment. Training stays idle.')}</div>
      <Button variant="outline" onClick={discard ? close : exit}>{discard ? l('Сбросить','Discard') : l('Отмена','Cancel')}</Button>
      <Button disabled={!valid || busy || !report} title={!report ? l('Сначала проверьте примеры','Score examples first') : undefined}
        onClick={() => apply(formula)}>{l('Применить формулу','Apply formula')}</Button>
    </footer>
  </dialog>, document.body)
}
