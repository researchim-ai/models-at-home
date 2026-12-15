import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { api } from '@/api/client'
import type { OptimizerName, OptimizerSettings } from '@/api/types'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { availableOptimizer, type OptimizerContext } from './optimizers'

interface Props {
  settings: OptimizerSettings & OptimizerContext
  change: (patch: OptimizerSettings) => void
  vision?: boolean
}

export function OptimizerControls({ settings, change, vision }: Props) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const name = settings.optimizer ?? 'adamw'
  const { data } = useQuery({ queryKey: ['training', 'optimizers'], queryFn: api.optimizerMethods,
    staleTime: 60000, enabled: ['muon', 'galore', 'adafactor'].includes(name) })
  const method = Array.isArray(data) ? data.find(item => item.id === name) : undefined
  const guide = method?.[ru ? 'ru' : 'en']
  const choices: [OptimizerName, string][] = [
    ['adamw', 'AdamW'], ['muon', 'Muon + AdamW'], ['galore', 'GaLore AdamW'], ['adafactor', 'Adafactor'],
  ]
  if (!vision) choices.push(['adamw_8bit', 'AdamW 8-bit'], ['magma_adamw', 'Magma AdamW'])
  const options = choices.map(([value, label]) => ({ value, label, disabled: !availableOptimizer(value, settings) }))
  const field = (key: 'galore_rank' | 'galore_gap' | 'galore_scale' | 'muon_lr',
    label: string, initial: number, max: number, step = 1) => (
    <label className="block space-y-1">{label}
      <Input type="number" min={step} max={max} step={step} value={settings[key] ?? initial}
        onChange={event => change({ [key]: Number(event.target.value) })}
        onBlur={event => {
          if (!event.target.validity.valid) change({ [key]: initial })
        }}/>
    </label>
  )
  return <div className="space-y-2 text-xs">
    <label className="block space-y-1">{ru ? 'Оптимизатор' : 'Optimizer'}
      <Select data-training-field="parameters" aria-label="Optimizer" options={options} value={name}
        onChange={event => change({ optimizer: event.target.value as OptimizerName })}/>
    </label>
    {options.some(o => o.disabled) && <p className="text-muted-foreground">
      {settings.stage?.endsWith('grpo') || settings.training_backend === 'unsloth' || settings.peft_variant === 'loraplus'
        ? (ru ? 'Для этого режима доступно семейство AdamW.' : 'This mode supports the AdamW family.')
        : (ru ? 'Muon и GaLore требуют полного обучения. GaLore и Adafactor работают на одном устройстве.'
          : 'Muon and GaLore require full training. GaLore and Adafactor use a single device.')}
    </p>}
    {name === 'galore' && <div className="grid grid-cols-2 gap-2">
      {field('galore_rank', ru ? 'Ранг' : 'Rank', 64, 4096)}
      {field('galore_gap', ru ? 'SVD каждые N шагов' : 'SVD every N steps', 200, 100000)}
      {field('galore_scale', ru ? 'Масштаб' : 'Scale', 1, 100, .001)}
    </div>}
    {name === 'muon' && <>
      {field('muon_lr', ru ? 'Шаг Muon' : 'Muon LR', .02, 1, .000001)}
      <Select aria-label="Muon scaling" options={[{ value: 'original', label: 'Original' },
        { value: 'match_rms_adamw', label: 'Match AdamW RMS' }]}
        value={settings.muon_adjust_lr_fn ?? 'original'}
        onChange={e => change({ muon_adjust_lr_fn: e.target.value as OptimizerSettings['muon_adjust_lr_fn'] })}/>
    </>}
    {guide && <details className="rounded-md border p-2 leading-relaxed">
      <summary className="cursor-pointer">{ru ? 'Как работает' : 'How it works'} · {method.label}</summary>
      <p className="mt-2">{guide.use}</p>
      <code className="block my-2 break-words">{guide.formula}</code>
      <p>{guide.experiment}</p>
      <p className="my-1 text-muted-foreground">{guide.diagnostic}</p>
      <a href={method.url} target="_blank" rel="noreferrer" className="underline">{ru ? 'Источник' : 'Source'} ↗</a>
    </details>}
  </div>
}
