import {PolicyLesson, usePolicies} from './AlgorithmGuide'
import {useTranslation} from 'react-i18next'
import type {PolicyDefaults} from '@/api/endpoints/pipelines'
import {Select} from '@/components/ui/select'

export function PolicySelect({value, onChange, native=true, kind="llm", label}:{
  value:string
  onChange:(id:string,defaults:PolicyDefaults)=>void
  native?:boolean
  kind?:'llm'|'vlm'
  label:string
}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const query=usePolicies()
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
    {current?.guide && <details key={current.id} className="space-y-3 rounded-lg border p-3 text-xs">
      <summary className="cursor-pointer font-medium">{ru?'Как работает метод и какие данные нужны':'How it works and what data to use'}</summary>
      <PolicyLesson policy={current} kind={kind}/>
    </details>}
    {current?.native_only && !native && <p role="alert" className="text-xs text-warning">
      {ru?'Выберите одно устройство и отключите pure FP16.':'Select a single device and disable pure FP16.'}
    </p>}
    {!query.isPending && !current && <div role="alert" className="text-xs text-warning">
      {ru?'Алгоритм недоступен. ':'Objective unavailable. '}
      <button type="button" className="underline" onClick={()=>void query.refetch()}>{ru?'Обновить':'Retry'}</button>
    </div>}
  </>
}
