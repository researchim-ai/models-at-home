import {useQuery} from '@tanstack/react-query'
import {useTranslation} from 'react-i18next'
import {api} from '@/api/client'
import type {AdapterSettings} from '@/api/types'
import {Input} from '@/components/ui/input'
import {Select} from '@/components/ui/select'

interface Props {
  settings:AdapterSettings
  change:(patch:AdapterSettings)=>void
  stage:string
  backend?:string
  lr:number
  vision?:boolean
  steps?:number
}

export function AdapterControls({settings,change,stage,backend,lr,vision,steps}:Props){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const query=useQuery({queryKey:['training','adapters'],queryFn:api.adapterMethods,staleTime:60000})
  const methods=Array.isArray(query.data)?query.data:[]
  const variant=settings.peft_variant??'lora'
  const method=methods.find(m=>m.id===variant)
  const guide=method?.[ru?'ru':'en']
  const rank=settings.lora_r??16
  const target=settings.adalora_target_r??4
  const ratio=settings.loraplus_ratio??16
  const alpha=settings.lora_alpha??32
  const options=methods.map(({id,label})=>({
    label,value:id,disabled:(id==='adalora'&&!stage.endsWith('sft'))||
      (backend==='unsloth'&&!['lora','rslora'].includes(id)),
  }))
  return <div className="space-y-2 text-xs">
    <label className="block space-y-1">
      <span>{l('Метод адаптации','Adapter method')}</span>
      <Select aria-label="PEFT" value={variant} disabled={!options.length} options={options}
        onChange={event=>change({peft_variant:event.target.value})}/>
    </label>
    {query.error&&<p role="alert">{String(query.error)}</p>}
    {vision&&<div className="grid grid-cols-2 gap-2">
      <label>{l('Ранг','Rank')}<Input type="number" min={1} max={512} value={rank} onChange={e=>change({lora_r:Number(e.target.value)})}/></label>
      <label>Alpha<Input type="number" min={1} value={alpha} onChange={e=>change({lora_alpha:Number(e.target.value)})}/></label>
    </div>}
    {variant==='adalora'&&<>
      <label className="block">{l('Целевой средний ранг','Target average rank')}
        <Input type="number" min={1} max={rank-1} value={target} onChange={e=>change({adalora_target_r:Number(e.target.value)})}/>
      </label>
      {(target<1||target>=rank||(steps??0)<4)&&<p role="alert">{l('Нужны минимум 4 шага и целевой ранг от 1 до','Use at least 4 steps and target rank from 1 to')} {rank-1}.</p>}
      <p>{l('Сохранится адаптер. Возобновление недоступно.','Adapter export only. Resume is unavailable.')}</p>
    </>}
    {variant==='loraplus'&&<>
      <label className="block">{l('Множитель скорости B','B learning rate multiplier')}
        <Input type="number" min={1.01} max={128} step="any" value={ratio} onChange={e=>change({loraplus_ratio:Number(e.target.value)})}/>
      </label>
      <p className="font-mono">A {lr.toExponential(2)} · B {(lr*ratio).toExponential(2)}</p>
    </>}
    {variant==='dora'&&<p>{l('Результат сохранится как адаптер.','The result is saved as an adapter.')}</p>}
    {guide&&<div className="space-y-1 rounded-md bg-muted p-2 leading-relaxed">
      <code className="break-words">{guide.formula}</code>
      {rank>0&&['lora','rslora'].includes(variant)&&<p>{l('Масштаб','Scale')} × {(alpha/(variant==='lora'?rank:Math.sqrt(rank))).toFixed(3)}</p>}
      <p>{guide.use}</p>
      <details>
        <summary className="cursor-pointer">{l('Как сравнить','How to compare')}</summary>
        <p>{guide.experiment} {guide.diagnostic}</p>
        <a target="_blank" rel="noreferrer" className="underline" href={'https://arxiv.org/abs/'+method?.paper}>arXiv ↗</a>
      </details>
    </div>}
    {backend==='unsloth'&&<p>{l('В Unsloth доступны LoRA и rsLoRA.','Unsloth supports LoRA and rsLoRA here.')}</p>}
  </div>
}
