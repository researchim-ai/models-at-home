import {useState} from 'react'
import {useTranslation} from 'react-i18next'
import {ChevronUp, ChevronDown, X} from 'lucide-react'
import {graphInputs, initialParams, type BuilderBlock, type BlockDefinition} from '@/lib/builder'
import {bypassBlock, insertOnEdge, isJoin, reorderInput} from '@/lib/architectureGraph'

interface Props {
  blocks:BuilderBlock[]
  target:BuilderBlock
  slot:number
  choose:(index:number)=>void
  widths:Map<string,number>
  definitions?:BlockDefinition[]
  change:(next:BuilderBlock[])=>void
  inspect?:(id:string)=>void
}

export function GraphInputs({blocks,target,slot,choose,widths,definitions=[],change,inspect}:Props){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const [type,setType]=useState('rmsnorm')
  const bypass=bypassBlock(blocks,target.id)
  const inputs=graphInputs(blocks,blocks.indexOf(target))
  const index=slot<inputs.length?slot:0
  const source=inputs[index]
  const width=widths.get(source)
  const expected=target.type==='linear'?Number(target.params.in_features):
    ['add','multiply'].includes(target.type)?widths.get(inputs[index===0?1:0]):undefined
  const project=!!expected && width!==expected
  const types=[...new Set(['rmsnorm','linear',...definitions.map(d=>d.type)])]
    .filter(t=>!isJoin(t)&&!t.endsWith('_embedding')&&!['custom_op','inline_code'].includes(t))
  const insert=(kind:string,output?:number)=>{
    if(!width) return
    const params=initialParams(kind,{hidden:width,vocab:50257,positions:2048},definitions)
    if(kind==='linear') Object.assign(params,{in_features:width,out_features:output??width})
    const id=kind+'_'+crypto.randomUUID()
    const next=insertOnEdge(blocks,target.id,index,{id,type:kind,params,inputs:[]})
    if(next!==blocks){change(next);inspect?.(id)}
  }
  const action='rounded-md border bg-background px-2 py-1.5 hover:bg-accent disabled:opacity-40'
  return <section className="space-y-2 rounded-lg border bg-card p-3" aria-label={l('Настройка входов','Edit inputs')}>
    <div className="flex items-center justify-between gap-2">
      <strong className="truncate" title={target.id}>{l('Входы','Inputs')} · {target.type}</strong>
      {target.type==='concat'&&<span className="text-muted-foreground">{l('Порядок влияет на результат','Order affects the output')}</span>}
    </div>
    <div className="max-h-36 space-y-1 overflow-auto">
      {inputs.map((parent,i)=><div key={parent} className="flex items-center gap-1">
        <button type="button" aria-pressed={i===index} title={parent} onClick={()=>choose(i)}
          className="flex min-w-0 flex-1 items-center gap-2 rounded-md border px-2 py-1.5 aria-pressed:border-primary aria-pressed:bg-primary/5">
          <span className="font-mono">{i+1}</span><span className="truncate">{parent}</span>
          <span className="ml-auto font-mono text-muted-foreground">{widths.get(parent)??'IDs'}</span>
        </button>
        {inputs.length>1&&<>
          {([-1,1] as const).map(direction=><button type="button" key={direction} className={action}
            disabled={!inputs[i+direction]} aria-label={direction<0?l('Выше','Move up')+' '+parent:l('Ниже','Move down')+' '+parent}
            onClick={()=>{change(reorderInput(blocks,target.id,i,direction));choose(i+direction)}}>
            {direction<0?<ChevronUp size={13}/>:<ChevronDown size={13}/>}
          </button>)}
          <button type="button" className={action} aria-label={l('Убрать вход ','Remove input ')+parent}
            onClick={()=>{change(blocks.map(b=>b!==target?b:{...b,inputs:inputs.filter((_,k)=>k!==i)}));choose(0)}}>
            <X size={13}/>
          </button>
        </>}
      </div>)}
    </div>
    {width!=null&&<div className="flex flex-wrap items-center gap-2">
      {blocks.length>=256?<p>{l('Достигнут лимит в 256 блоков','Limit of 256 blocks reached')}</p>:<>
        <select className="min-w-0 rounded-md border bg-background p-1.5" aria-label={l('Тип вставляемого блока','Insert block type')}
          value={type} onChange={event=>setType(event.target.value)}>
          {types.map(t=><option key={t}>{t}</option>)}
        </select>
        <button type="button" className={action} onClick={()=>insert(type)}>{l('Вставить перед входом ','Insert before input ')}{index+1}</button>
        {project&&<button type="button" className={action+' text-primary'} onClick={()=>insert('linear',expected)}>
          {l('Согласовать ширину','Match width')} · Linear {width} → {expected}
        </button>}
      </>}
    </div>}
    {bypass&&<button type="button" className="text-muted-foreground hover:text-destructive underline underline-offset-2"
      onClick={()=>{change(bypass);inspect?.(source)}}>
      {l('Убрать блок и соединить его соседей','Remove block and reconnect its neighbors')}
    </button>}
  </section>
}
