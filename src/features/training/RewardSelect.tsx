import { useState } from 'react'
import { FlaskConical } from 'lucide-react'
import { library } from '../rewards/library'
import { RewardLab } from '../rewards/RewardLab'
import type { RewardRecipe } from '@/api/endpoints/pipelines'
import type { RewardScores, SecondaryReward } from '@/api/endpoints/pipelines'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { api } from '@/api/client'
import { Select } from '@/components/ui/select'

interface RewardProps {
  kind: 'llm' | 'vlm'
  value: string
  native?: boolean
  secondary?: SecondaryReward
  recipe?: RewardRecipe
  onChange: (value: string, mix?: SecondaryReward, recipe?: RewardRecipe) => void
}

export function RewardSelect({ kind, value, native = true, secondary, recipe, onChange }: RewardProps) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const query = useQuery({
    queryKey: ['training', 'rewards', kind],
    queryFn: () => api.trainingRewards(kind),
    staleTime: 60_000,
  })
  const choices = Array.isArray(query.data) ? query.data : []
  const rules = library((a,b) => ru ? a : b, choices)
  const current = choices.find(item => item.id === value)
  const alternatives = choices.filter(item => item.mixable && item.id !== value)
  const mix = alternatives.find(item => item.id === secondary?.id)
  const [open, setOpen] = useState(false)
  const [reference, setReference] = useState('')
  const [answer, setAnswer] = useState('')
  const example = { primary: value, secondary, reference, answer }
  const key = JSON.stringify(example)
  const [preview, setPreview] = useState<{ key: string; scores?: RewardScores; error?: string }>()
  const [busy, setBusy] = useState(false)
  const result = preview?.key === key ? preview : undefined
  async function check() {
    setBusy(true)
    try {
      setPreview({ key, scores: await api.previewReward(kind, example) })
    } catch (error) {
      setPreview({ key, error: String(error) })
    } finally { setBusy(false) }
  }
  const editor = <>
    {native && <Button type="button" className="w-full" variant="outline" size="sm" onClick={() => setOpen(true)}>
      <FlaskConical className="size-4 text-primary"/> {recipe ? (ru ? 'Изменить формулу' : 'Edit formula') : 'Reward Lab'}
    </Button>}
    {native && open && <RewardLab kind={kind} choices={choices} primary={value} secondary={secondary}
      recipe={recipe} close={() => setOpen(false)} apply={next => { onChange('exact_match', undefined, next); setOpen(false) }} />}
  </>
  if (recipe) return <div className="rounded-lg border p-2 text-xs space-y-2">
    <strong>Reward Lab · {recipe.terms.length}{recipe.neural && ' + Neural RM'}</strong>
    {recipe.terms.map(term => <div key={term.id} className="flex justify-between gap-1">
      <span className="break-words min-w-0">{rules.find(r => r.id === term.id)?.name ?? term.id}{term.param && <small className="block truncate text-muted-foreground" title={term.param}>{term.param}</small>}</span>
      <span className={term.weight < 0 ? 'text-destructive' : 'text-success'}>{term.weight > 0 ? '+' : ''}{term.weight}</span>
    </div>)}
    {!native && <p role="alert" className="text-warning">{ru ? 'Выберите одно устройство и отключите pure FP16.' : 'Select one device and disable pure FP16.'}</p>}
    {editor}
    <button className="underline" type="button" onClick={() => onChange('exact_match')}>{ru ? 'Вернуться к Exact Match' : 'Reset to Exact Match'}</button>
  </div>
  return <>
    {editor}
    <Select aria-label={kind.toUpperCase() + ' GRPO reward'} value={value}
      onChange={event => onChange(event.target.value)}
      options={[
        ...(!current ? [{ value, label: value, disabled: true }] : []),
        ...choices.map(item => ({
          value: item.id, label: item.label, disabled: item.api_only || (item.native_only && !native),
        })),
      ]} />
    {secondary && (!native || !mix || !current?.mixable) && <div role="alert" className="text-xs text-warning">
      {ru ? 'Смешивание недоступно.' : 'Mixing unavailable.'}{' '}
      <button type="button" className="underline" onClick={() => onChange(value)}>{ru ? 'Убрать вторую награду' : 'Remove second reward'}</button>
    </div>}
    {native && current?.mixable && <div className="space-y-2 rounded-md border p-2 text-xs">
      {alternatives.length > 0 && <Select aria-label={ru ? 'Вторая награда' : 'Second reward'}
        value={secondary?.id ?? ''} options={[
          { value: '', label: ru ? 'Без второй награды' : 'No second reward' },
          ...alternatives.map(item => ({ value: item.id, label: item.label })),
        ]} onChange={event => {
          const id = event.target.value
          onChange(value, id ? { id, percent: secondary?.percent ?? 30 } : undefined)
        }} />}
      {secondary && mix && <label className="block">
        <span className="flex flex-wrap justify-between gap-1">
          <span>{current.label} · {100 - secondary.percent}%</span><span>{mix.label} · {secondary.percent}%</span>
        </span>
        <input type="range" min={1} max={99} className="w-full accent-primary"
          aria-label={ru ? 'Вес второй награды' : 'Second reward weight'}
          value={secondary.percent} onChange={event => onChange(value, { ...secondary, percent: Number(event.target.value) })} />
      </label>}
      <details>
        <summary className="cursor-pointer font-medium">{ru ? 'Проверить на примере' : 'Test an example'}</summary>
        <div className="mt-2 space-y-2">
          <Input aria-label={ru ? 'Эталон' : 'Reference'} placeholder={ru ? 'Эталон' : 'Reference'}
            value={reference} maxLength={8192} onChange={e => setReference(e.target.value)} />
          <Input aria-label={ru ? 'Ответ модели' : 'Model answer'} placeholder={ru ? 'Ответ модели' : 'Model answer'}
            value={answer} maxLength={8192} onChange={e => setAnswer(e.target.value)} />
          <Button size="sm" variant="outline" type="button" disabled={busy || !reference.trim()} onClick={check}>
            {ru ? 'Рассчитать награду' : 'Calculate reward'}
          </Button>
          {result?.error && <p role="alert" className="text-destructive">{result.error}</p>}
          {result?.scores && <output className="block space-y-1 tabular-nums">
            {mix && <span className="block">{current.label} {result.scores.primary.toFixed(3)} · {mix.label} {result.scores.secondary?.toFixed(3)}</span>}
            <strong>{ru ? 'Итого' : 'Total'} {result.scores.total.toFixed(3)}</strong>
          </output>}
        </div>
      </details>
    </div>}
    {current?.native_only && !native && <p role="alert" className="text-xs text-warning">
      {ru ? 'Выберите одно устройство и отключите pure FP16.' : 'Select one device and disable pure FP16.'}
    </p>}
    {!query.isPending && !current && <div role="alert" className="text-xs text-warning">
      {ru ? 'Функция награды недоступна. ' : 'Reward unavailable. '}
      <button type="button" className="underline" onClick={() => void query.refetch()}>
        {ru ? 'Обновить' : 'Retry'}
      </button>
    </div>}
  </>
}
