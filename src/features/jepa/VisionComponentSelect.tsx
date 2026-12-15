import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { api } from '@/api/client'
import type { VisionComponent } from '@/api/endpoints/jepa'
import { Select } from '@/components/ui/select'

export function VisionComponentSelect({value, onChange}: {
  value?: VisionComponent | null
  onChange: (value: VisionComponent | null) => void
}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const query = useQuery({queryKey:['jepa','components'], queryFn:api.jepaComponents, retry:false})
  const items = Array.isArray(query.data) ? query.data : []
  const missing = value && !items.some(item => item.id === value.id && item.sha256 === value.sha256)
  const title = ru ? 'Энкодер изображения' : 'Image encoder'
  return <section className="col-span-full min-w-0 space-y-2 rounded-lg border p-3 text-xs">
    <div className="flex items-center justify-between gap-2">
      <strong>{title}</strong>
      <button type="button" className="text-primary underline" disabled={query.isFetching}
        onClick={() => query.refetch()}>{ru?'Обновить':'Refresh'}</button>
    </div>
    <Select aria-label={title} value={missing ? 'missing' : value?.id ?? ''}
      onChange={event => onChange(items.find(item => item.id === event.target.value) ?? null)}
      options={[
        {value:'', label:ru?'С нуля':'From scratch'},
        ...(missing ? [{value:'missing', label:value.method+' · '+value.id.slice(0,8), disabled:true}] : []),
        ...items.map(item => ({value:item.id, label:item.method.toUpperCase()+' · '+item.id.slice(0,8)})),
      ]}/>
    {query.isError || (missing && !query.isFetching)
      ? <p role="alert" className="text-destructive">{ru?'Не удалось подтвердить веса. Обновите список или выберите другой энкодер.':'Weights unavailable. Refresh or choose another encoder.'}</p>
      : !items.length && !query.isFetching && <p className="text-muted-foreground">{ru?'Обучите энкодер на изображениях в Self-Supervised, чтобы выбрать его здесь.':'Train an image encoder in Self-Supervised to use it here.'}</p>}
    {value && <>
      <label className="flex items-center gap-2"><input type="checkbox" checked={value.frozen}
        onChange={e=>onChange({...value, frozen:e.target.checked})}/>
        {ru?'Заморозить энкодер':'Freeze encoder'}</label>
      <p className="text-muted-foreground" title={value.sha256}>RGB 64×64 · SHA-256 {value.sha256.slice(0,12)}</p>
      <p className="text-muted-foreground">{value.frozen
        ? (ru?'Веса JEPA сохраняются, проекция обучается.':'JEPA weights stay fixed. The projection trains.')
        : (ru?'Копия JEPA обучается вместе с моделью.':'A copy of JEPA trains with the model.')}</p>
    </>}
  </section>
}
