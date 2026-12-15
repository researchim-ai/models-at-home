import { useTranslation } from 'react-i18next'
import { Slider } from '@/components/ui/slider'
import type { PolicyOption } from '@/api/endpoints/pipelines'
import type { PreferenceSettings } from './preferences'

export function MethodParameters({policy,values,change}: {
  policy:PolicyOption; values?:Record<string,number>; change:(values:Record<string,number>)=>void
}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  return <>{policy.parameters?.map(field=>{
    const label = ru ? field.label_ru : field.label
    return <Slider key={field.key} label={label} aria-label={label}
      value={values?.[field.key] ?? field.default} min={field.min} max={field.max} step={field.step}
      onValueChange={value=>change({...values,[field.key]:value})}/>
  })}</>
}

export function PreferencePanel({ policy, vision = false, settings, change }: {
  policy?: PolicyOption; vision?: boolean; settings: PreferenceSettings; change: (patch: PreferenceSettings) => void
}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  if (!policy?.mode) return null
  const fields = <MethodParameters policy={policy} values={settings.policy_params} change={policy_params=>change({policy_params})}/>
  if (policy.mode === 'rollout') return fields
  const sample = policy.examples?.[vision ? 'vlm' : 'llm']
  return <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-3 text-xs">
    {fields}
    {sample && <>
      <strong>{ru ? 'Одна строка JSONL' : 'One JSONL row'}</strong>
      <pre className="select-all whitespace-pre-wrap break-words rounded-md bg-muted p-2 text-[11px] leading-relaxed">{JSON.stringify(sample)}</pre>
    </>}
    {policy.controls?.map(field=><Slider key={field.key} label={field.label} aria-label={field.label}
      value={settings[field.key] ?? field.default} min={field.min} max={field.max} step={field.step}
      onValueChange={value => change({[field.key]:value})}/>)}
    <p className="leading-relaxed text-muted-foreground">{policy.guide?.[ru?'ru':'en'].formula}</p>
  </div>
}
