import {useQuery} from '@tanstack/react-query'
import {useTranslation} from 'react-i18next'
import {api} from '@/api/client'
import type {PolicyDefaults} from '@/api/endpoints/pipelines'
import {Select} from '@/components/ui/select'

export function PolicySelect({value, onChange, native=true, label}:{
  value:string
  onChange:(id:string,defaults:PolicyDefaults)=>void
  native?:boolean
  label:string
}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const query=useQuery({queryKey:['training','objectives'], queryFn:api.trainingObjectives, staleTime:60000})
  const options=Array.isArray(query.data)?query.data:[]
  const current=options.find(o=>o.id===value)
  return <>
    <Select aria-label={label} value={value}
      options={[
        ...(!current?[{value,label:value.toUpperCase(),disabled:true}]:[]),
        ...options.map(o=>({value:o.id,label:o.label,disabled:o.native_only&&!native})),
      ]}
      onChange={event=>{
        const chosen=options.find(o=>o.id===event.target.value)
        if(chosen) onChange(chosen.id,chosen.text_defaults)
      }} />
    {current && <p className="text-xs leading-relaxed text-muted-foreground">
      {ru?current.description_ru:current.description}
    </p>}
    {current?.native_only && !native && <p role="alert" className="text-xs text-warning">
      {ru?'Выберите одно устройство и отключите pure FP16.':'Select a single device and disable pure FP16.'}
    </p>}
    {!query.isPending && !current && <div role="alert" className="text-xs text-warning">
      {ru?'Алгоритм недоступен. ':'Objective unavailable. '}
      <button type="button" className="underline" onClick={()=>void query.refetch()}>{ru?'Обновить':'Retry'}</button>
    </div>}
  </>
}
