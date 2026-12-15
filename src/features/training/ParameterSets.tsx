import { useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Bookmark, Download, Upload, Undo2 } from 'lucide-react'
import type { PipelineKind } from '@/api/endpoints/pipelines'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { parameterScope, validSet, pickValues, reversibleFields, type Parameter, type Parameters, type ParameterSet } from './parameterSchema'

type Props = {
  policy?: import('@/api/endpoints/pipelines').PolicyOption
  kind: PipelineKind
  config: Record<string, unknown>
  apply: (values: Parameters) => void
  disabled?: boolean
}

export function ParameterSets(props: Props) {
  const context = parameterScope(props.kind, props.config, props.policy)
  return <Editor key={context.scope} {...props} context={context} />
}

function Editor({ context, apply, disabled }: Props & { context: ReturnType<typeof parameterScope> }) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const l = (a: string, b: string) => ru ? a : b
  const storageKey = 'mah.parameters.v1/' + context.scope
  const file = useRef<HTMLInputElement>(null)
  const [name, setName] = useState('')
  const [selected, select] = useState<ParameterSet>()
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState(false)
  const [items, setItems] = useState<ParameterSet[]>([])
  const [excluded, setExcluded] = useState<Parameter[]>([])
  const [undo, setUndo] = useState<{ previous: Parameters; applied: Parameters }>()
  const changes = selected ? context.fields.filter(key => selected.values[key] !== context.values[key]) : []
  const saved = selected !== undefined && items.includes(selected)
  const draft: ParameterSet = { version: 1, scope: context.scope, name: name.trim(), values: context.values }

  const checked = changes.filter(key => !excluded.includes(key))
  const patch = selected ? pickValues(selected.values, checked) : {}
  const restore = undo ? reversibleFields(context.values, undo.applied, undo.previous) : []
  const reversePatch = undo ? pickValues(undo.previous, restore) : {}
  function compatible(values: Parameters) {
    return validSet({ ...draft, name: 'preview', values: { ...context.values, ...values } }, context)
  }
  const invalid = checked.length > 0 && !compatible(patch)
  const undoInvalid = restore.length > 0 && !compatible(reversePatch)

  function choose(item?: ParameterSet) {
    setExcluded([])
    select(item)
    setConfirm(false)
    setNotice('')
    setError('')
  }

  function read(): ParameterSet[] {
    const parsed: unknown = JSON.parse(localStorage.getItem(storageKey) ?? '[]')
    if (!Array.isArray(parsed) || !parsed.every(item => validSet(item, context))) throw Error()
    return parsed
  }

  function persist(remove = false) {
    try {
      const current = read()
      if (!remove && current.some(item => item.name === draft.name)) {
        setError(l('Это имя уже занято.', 'That name is already in use.'))
        return
      }
      const next = remove ? current.filter(item => item.name !== selected?.name) : [...current, draft]
      localStorage.setItem(storageKey, JSON.stringify(next))
      setItems(next)
      choose(remove ? undefined : draft)
      setName('')
      setNotice(remove ? l('Набор удалён.', 'Set removed.') : l('Сохранено на этом устройстве.', 'Saved on this device.'))
    } catch { setError(l('Не удалось изменить локальные наборы.', 'Unable to update local sets.')) }
  }

  async function load(input: File) {
    choose()
    try {
      if (input.size > 16384) throw Error()
      const item: unknown = JSON.parse(await input.text())
      if (!validSet(item, context)) throw Error()
      choose(item)
      setName(item.name)
    } catch {
      setError(l('Проверьте формат JSON, этап и режим обучения.', 'Check the JSON format, stage and training mode.'))
    }
  }

  function download(item: ParameterSet) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(item, null, 2)], { type: 'application/json' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'studio-' + item.scope.replaceAll('/', '-') + '.json'
    document.body.append(link)
    link.click()
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return <details className="mb-3 rounded-md border text-xs" onToggle={event => {
    if (!event.currentTarget.open) return
    try { setItems(read()); choose() } catch { setError(l('Не удалось прочитать наборы.', 'Unable to read local sets.')) }
  }}>
    <summary className="cursor-pointer px-3 py-2 font-medium">
      <Bookmark className="inline size-3.5 mx-1" />{l('Наборы параметров', 'Parameter sets')}
      <span className="ml-2 text-muted-foreground">{context.scope.replaceAll('/', ' · ')}</span>
    </summary>
    <div className="space-y-3 px-3 pb-3">
      <p className="text-muted-foreground">{l('Переносите числовые настройки между запусками. Модель, данные, устройство и алгоритм останутся прежними.',
        'Reuse numeric settings across runs. Your model, data, device and algorithm stay unchanged.')}</p>
      <div className="flex flex-wrap gap-2">
        <Input aria-label={l('Имя набора', 'Set name')} className="h-8 w-44 grow" maxLength={60}
          placeholder={l('Имя нового набора', 'New set name')} value={name} onChange={event => setName(event.target.value)} />
        <Button type="button" size="sm" disabled={!validSet(draft, context)} onClick={() => persist()}>
          {l('Сохранить текущие', 'Save current')}
        </Button>
        <Button type="button" variant="outline" size="sm" onClick={() => file.current?.click()}>
          <Upload className="size-3.5" />{l('Импорт JSON', 'Import JSON')}
        </Button>
        <input hidden ref={file} type="file" accept=".json,application/json" onChange={event => {
          const input = event.target.files?.[0]
          event.target.value = ''
          if (input) void load(input)
        }} />
      </div>
      {name.trim() && !validSet(draft, context) && <p role="alert" className="text-warning">
        {l('Проверьте числовые настройки и размер батча.', 'Check numeric settings and batch size.')}
      </p>}
      {items.length > 0 && <Select aria-label={l('Сохранённые наборы', 'Saved sets')} value={saved ? selected?.name : ''}
        options={[{ value: '', label: l('Выберите набор для сравнения', 'Choose a set to compare') },
          ...items.map(item => ({ label: item.name, value: item.name }))]}
        onChange={event => choose(items.find(item => item.name === event.target.value))} />}
      {selected && <div className="rounded-md bg-muted/50 p-3 space-y-2">
        <strong className="break-all">{selected.name}</strong>
        {changes.length > 1 && <div className="flex items-center justify-between gap-2">
          <span>{l('Выбрано изменений', 'Changes selected')} · {checked.length} / {changes.length}</span>
          <button type="button" className="underline underline-offset-2"
            onClick={() => setExcluded(checked.length === changes.length ? changes : [])}>
            {checked.length === changes.length ? l('Снять выбор', 'Clear selection') : l('Выбрать все', 'Select all')}
          </button>
        </div>}
        <div className="grid gap-1 tabular-nums [grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr))]">
          {context.fields.map(key => {
            const changed = changes.includes(key)
            const label = key.replaceAll('_', ' ')
            return <label key={key} className={`flex items-center gap-2 rounded px-2 py-1.5 ${changed
              ? 'cursor-pointer bg-background hover:bg-accent' : 'text-muted-foreground'}`}>
              {changed && <input type="checkbox" className="accent-primary" checked={checked.includes(key)}
                aria-label={label} onChange={event => setExcluded(event.target.checked
                  ? excluded.filter(field => field !== key) : [...excluded, key])} />}
              <span className="flex-1">{label}</span>
              <span>{changed && <span className="text-muted-foreground">{context.values[key]} → </span>}
                <strong>{selected.values[key]}</strong></span>
            </label>
          })}
        </div>
        {invalid && <p role="alert" className="text-warning">{l(
          'Проверьте выбранные значения. В GRPO размер обучающего батча не может превышать число промптов × размер группы.',
          'Check the combined settings. GRPO train batch size cannot exceed prompt batch size × group size.')}</p>}
        <div className="flex flex-wrap gap-2">
          <Button type="button" size="sm" disabled={disabled || invalid || !checked.length} onClick={() => {
            setUndo({ previous: pickValues(context.values, checked), applied: patch })
            apply(patch)
            setExcluded(context.fields)
            setConfirm(false)
            setNotice(l('Параметры применены. Проверьте конфигурацию перед запуском.', 'Settings applied. Check the configuration before launch.'))
          }}>{changes.length ? l('Применить', 'Apply') + ' · ' + checked.length : l('Настройки совпадают', 'Settings match')}</Button>
          <Button type="button" size="sm" variant="outline" onClick={() => download(selected)}>
            <Download className="size-3.5" />JSON
          </Button>
          {saved && <Button type="button" size="sm" variant={confirm ? 'destructive' : 'ghost'}
            onClick={() => confirm ? persist(true) : setConfirm(true)}>
            {confirm ? l('Подтвердить удаление', 'Confirm removal') : l('Удалить', 'Remove')}
          </Button>}
          {confirm && <Button type="button" size="sm" variant="ghost" onClick={() => setConfirm(false)}>{l('Отмена', 'Cancel')}</Button>}
        </div>
      </div>}
      {undo && restore.length > 0 && <div className="flex flex-wrap items-center gap-2">
        <Button type="button" variant="outline" size="sm" disabled={disabled || undoInvalid} onClick={() => {
          apply(reversePatch)
          setUndo(undefined)
          setExcluded([])
          setNotice(l('Предыдущие значения восстановлены.', 'Previous values restored.'))
        }}>
          <Undo2 className="size-3.5" />{l('Отменить применение', 'Undo apply')} · {restore.length}
        </Button>
        <span className="text-muted-foreground">{undoInvalid
          ? l('Отмена приведёт к несовместимым настройкам.', 'Undo would produce incompatible settings.')
          : l('Ручные правки сохранятся.', 'Manual edits will be kept.')}</span>
      </div>}
      {notice && <p role="status">{notice}</p>}
      {error && <p role="alert" className="text-destructive">{error}</p>}
    </div>
  </details>
}
