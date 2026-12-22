import {useEffect, useMemo, useState} from 'react'
import {useTranslation} from 'react-i18next'
import {Background, Controls, Handle, Position, ReactFlow, useUpdateNodeInternals,
  type Node, type NodeProps, type ReactFlowInstance, type Edge} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import {GraphInputs} from './GraphInputs'
import {graphInputs, type BlockDefinition, type BuilderBlock} from '@/lib/builder'
import {autoLayout, connectBlocks, inspectGraph, isJoin, type Layout} from '@/lib/architectureGraph'
import type {LabAnalysis, ProbeResult, RuntimeSignalsData} from '@/lib/research'

interface Props {
  definitions?:BlockDefinition[]
  blocks:BuilderBlock[]
  selected?:string|null
  inspect?:(id:string)=>void
  analysis?:LabAnalysis|null
  probe?:ProbeResult|null
  live?:RuntimeSignalsData
  hidden?:number
  layout?:Layout
  move?:(layout:Layout)=>void
  change?:(blocks:BuilderBlock[])=>void
}
type GraphNode=Node<{
  title:string; issue?:string; detail:string; shape?:string; signal?:string
  bars?:number[]; ports:number; extra:boolean; active:boolean; inspect?:Props['inspect']
},'block'>

function BlockNode({id,data}:NodeProps<GraphNode>){
  const update=useUpdateNodeInternals()
  useEffect(()=>{update(id)},[id,data.ports,update])
  const content=<>
    <div className="flex items-center justify-between gap-1">
      <strong className="truncate">{data.title}</strong>
      <span className="font-mono text-[10px]">{data.shape}</span>
    </div>
    {id!=='input'&&<>
      <div className="truncate text-muted-foreground text-[10px]">{id}</div>
      <div className="border-t mt-1 pt-1 text-[10px] font-mono">{data.detail}</div>
      {data.signal&&<div className="text-[10px] font-mono text-primary">{data.signal}</div>}
      {data.bars&&<div className="mt-1 grid gap-1" aria-hidden="true">
        {data.bars.map((ratio,i)=><div key={i} className="h-1 rounded bg-muted overflow-hidden">
          <div className={i?'h-full bg-amber-500':'h-full bg-primary'} style={{width:(100*ratio)+'%'}}/>
        </div>)}
      </div>}
      {data.issue&&<div className="text-destructive text-[11px] font-medium">{data.issue}</div>}
    </>}
  </>
  return <div className="rounded-xl border bg-card text-card-foreground shadow-sm text-xs"
    style={{width:222,borderColor:data.issue?'var(--color-destructive)':data.active?'var(--color-primary)':undefined,outline:data.active?'1px solid var(--color-primary)':undefined}}>
    {Array.from({length:data.ports},(_,i)=><Handle key={i} id={String(i)} type="target" position={Position.Top}
      style={{left:((i+1)/(data.ports+1)*100)+'%',width:15,height:15,background:'var(--color-card)',color:'var(--color-foreground)',border:'1px solid var(--color-primary)',fontSize:10,textAlign:'center',lineHeight:'13px'}}>
      {data.extra&&i===data.ports-1?'+':i+1}
    </Handle>)}
    {data.inspect?<button type="button" className="block p-3 w-full text-left cursor-grab" title={id}
      aria-label={'Inspect '+id} aria-pressed={data.active} onClick={()=>data.inspect?.(id)}>{content}</button>
      :<div className="p-3" title={id}>{content}</div>}
    <Handle type="source" position={Position.Bottom} style={{width:14,height:14,background:'var(--color-primary)'}}/>
  </div>
}
const nodeTypes={block:BlockNode}
const magnitude=(v:number|null|undefined)=>v==null?'—':Number(v.toPrecision(3)).toString()
const short=new Intl.NumberFormat('en',{notation:'compact',maximumFractionDigits:2})

export function ArchitectureGraph({blocks,definitions,selected,inspect,analysis,probe,live,hidden=512,layout,move,change}:Props){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const [message,setMessage]=useState('')
  const [flow,setFlow]=useState<ReactFlowInstance<GraphNode,Edge>>()
  const [sizes,setSizes]=useState<Record<string,{width:number;height:number}>>({})
  const [drag,setDrag]=useState<Layout>({})
  const [large,expand]=useState(false)
  const base=useMemo(()=>autoLayout(blocks),[blocks])
  const [query,search]=useState('')
  const [port,setPort]=useState<{target:string;slot:number}>()
  const check=useMemo(()=>inspectGraph(blocks,hidden,ru),[blocks,hidden,ru])
  const issues=live||analysis?new Map<string,string>():check.issues
  const [onlyIssues,filterIssues]=useState(false)
  const [cursor,setCursor]=useState('')
  const matching=blocks.filter(b=>(!onlyIssues||!issues.size||issues.has(b.id))&&
    (b.type+' '+b.id).toLowerCase().includes(query.trim().toLowerCase()))
  const at=matching.findIndex(b=>b.id===cursor)
  const jump=(direction:number)=>{
    if(!matching.length) return
    const index=at<0?(direction>0?0:matching.length-1):(at+direction+matching.length)%matching.length
    const id=matching[index].id
    setCursor(id)
    inspect?.(id)
    const point=position(id)
    void flow?.setCenter(point.x+111,point.y+45,{zoom:1,duration:150})
  }
  const trace=new Map(analysis?.blocks.map(b=>[b.path,b]))
  const measured=new Map(probe?.blocks.map(b=>[b.path,b]))
  const captured=new Map(live?.blocks.map(b=>[b.path,b]))
  const metrics = blocks.map(({id})=>{
    const real=captured.get(id), sample=measured.get(id)
    return [real?.rms??sample?.last_activation?.rms??0,real?.gradient_rms_sampled??sample?.gradient_norm??0]
  })
  const peaks=[0,1].map(i=>Math.max(0,...metrics.map(pair=>pair[i])))
  const shape=(id:string)=>(trace.get(id)?.output_shape??captured.get(id)?.shape)?.join('×')
  const position=(id:string)=>drag[id]??(layout&&Object.hasOwn(layout,id)?layout[id]:base[id])
  const nodes:GraphNode[]=[{id:'input',type:'block',position:position('input'),
    data:{title:l('Вход','Input'),detail:'',active:false,ports:0,extra:false}}]
  const edges:Edge[]=[]
  blocks.forEach((b,index)=>{
    const parents=graphInputs(blocks,index)
    const row=trace.get(b.id), sample=measured.get(b.id), real=captured.get(b.id)
    const extra=!!change&&isJoin(b.type)&&(b.type!=='multiply'||parents.length<2)
    const detail=row?short.format(row.parameters*4)+' B · '+short.format(row.dense_macs_estimate)+' MAC'
      :real?l('Шаг ','Step ')+live?.step:l('Блок ','Block ')+(index+1)
    const signal=real?'RMS '+magnitude(real.rms)+' · ∇ RMS '+magnitude(real.gradient_rms_sampled)
      :sample?'RMS '+magnitude(sample.last_activation?.rms)+' · ‖∇‖ '+magnitude(sample.gradient_norm):undefined
    nodes.push({id:b.id,type:'block',position:position(b.id),data:{
      title:b.type+(b.type==='loop'&&!live?' ×'+(b.params.iterations??4):''),issue:issues.get(b.id),
      shape:shape(b.id),detail,signal,
      bars:signal?metrics[index].map((n,i)=>peaks[i]?n/peaks[i]:0):undefined,
      ports:parents.length+Number(extra),extra,active:selected===b.id,inspect,
    }})
    parents.forEach((source,slot)=>{
      const active=selected===source||(selected===b.id&&(!port||port.target!==b.id||port.slot===slot))
      edges.push({id:b.id+':'+slot,source,target:b.id,targetHandle:String(slot),
        label:shape(source)??row?.input_shapes?.[slot]?.join('×'),
        labelStyle:{fill:'var(--color-foreground)',fontSize:10},
        labelBgStyle:{fill:'var(--color-card)'},labelBgBorderRadius:4,
        style:{stroke:active?'var(--color-primary)':'var(--color-muted-foreground)',strokeWidth:active?2.5:1.4}})
    })
  })
  for(const node of nodes) node.measured=sizes[node.id]??{width:222,height:node.id==='input'?42:90}
  const focus=blocks.find(b=>b.id===selected)
  const fit=()=>void flow?.fitView({padding:.15,maxZoom:1.1,duration:200})
  const start=position('input')
  return <div className="space-y-2 text-xs">
    <div className="flex flex-wrap gap-2 items-center">
      <button type="button" className="rounded-md border px-2 py-1" onClick={fit}>{l('Весь граф','Fit graph')}</button>
      {move&&<button type="button" className="rounded-md border px-2 py-1" onClick={()=>{move({});setDrag({});requestAnimationFrame(fit)}}>{l('Выровнять','Auto layout')}</button>}
      <button type="button" className="rounded-md border px-2 py-1" onClick={()=>expand(!large)}>{large?l('Свернуть','Collapse'):l('Развернуть','Expand')}</button>
      <span className="ml-auto text-muted-foreground">{blocks.length} {l('бл.','blocks')} · {edges.length} {l('св.','edges')}</span>
    </div>
    <div className="flex flex-wrap gap-1 items-center">
      <input type="search" className="min-w-24 flex-1 rounded-md border bg-background px-2 py-1.5" value={query}
        aria-label={l('Найти блок','Find block')} placeholder={l('Поиск по типу или ID','Find by type or ID')}
        onChange={event=>{search(event.target.value);setCursor('')}}
        onKeyDown={event=>{if(event.key==='Enter'){event.preventDefault();jump(event.shiftKey?-1:1)}}}/>
      <span className="font-mono text-muted-foreground px-1">{at<0?matching.length:(at+1)+' / '+matching.length}</span>
      {[-1,1].map(d=><button type="button" className="border rounded-md px-2 py-1.5 disabled:opacity-40" key={d}
        disabled={!matching.length} onClick={()=>jump(d)}>{d===1?l('Далее','Next'):l('Назад','Prev')}</button>)}
      {!!issues.size&&<button type="button" aria-pressed={onlyIssues} className="rounded-md border px-2 py-1.5 text-destructive aria-pressed:border-destructive"
        onClick={()=>{filterIssues(!onlyIssues);search('');setCursor('')}}>{l('Ошибки','Issues')} · {issues.size}</button>}
    </div>
    {change&&<p className="text-muted-foreground">{l('Перетащите блок или соедините нижний выход с верхним входом. Нажмите на связь, чтобы вставить блок. Плюс добавляет ветку.','Drag blocks or wire a bottom output to a top input. Click a wire to insert a block. Plus adds a branch.')}</p>}
    {message&&<p role="alert" className="text-destructive">{message}</p>}
    {!!issues.size&&<div className="flex flex-wrap gap-2 text-destructive">{[...issues].slice(0,4).map(([id,text])=>
      <button type="button" key={id} onClick={()=>{inspect?.(id);void flow?.setCenter(position(id).x+111,position(id).y+45,{zoom:1})}}>{id.slice(0,16)} · {text}</button>)}</div>}
    <div className="overflow-hidden rounded-lg border bg-muted/20" style={{height:large?'78vh':460}} role="group" aria-label="Architecture dataflow">
      <ReactFlow<GraphNode,Edge> nodes={nodes} edges={edges} nodeTypes={nodeTypes} onInit={instance=>{
        setFlow(instance)
        void instance.setCenter(start.x+111,start.y+190,{zoom:.93})
      }} minZoom={.05} maxZoom={2} nodesConnectable={!!change} nodesDraggable={!!move}
        elementsSelectable={false} deleteKeyCode={null} preventScrolling={false}
        onNodesChange={changes=>{
          for(const c of changes) if(c.type==='dimensions'&&c.dimensions){
            const size=c.dimensions
            setSizes(old=>old[c.id]?.width===size.width&&old[c.id]?.height===size.height?old:{...old,[c.id]:size})
          }
          if(changes.some(c=>c.type==='position')) setDrag(old=>{
            const next={...old}
            for(const c of changes) if(c.type==='position'&&c.position&&c.dragging) next[c.id]=c.position
            return next
          })
        }}
        onNodeDragStop={(_,node)=>{move?.({...layout,[node.id]:node.position});setDrag({})}}
        onEdgeClick={change?(_,edge)=>{
          setPort({target:edge.target,slot:Number(edge.targetHandle)})
          inspect?.(edge.target)
          setMessage('')
        }:undefined}
        onConnect={({source,target,targetHandle})=>{
          try{change?.(connectBlocks(blocks,source,target,Number(targetHandle),ru));setMessage('')}
          catch(e){setMessage(String((e as Error).message))}
        }}>
        <Background gap={18} size={1.2}/>
        <Controls showInteractive={false}/>
      </ReactFlow>
    </div>
    {change&&focus&&<GraphInputs target={focus} definitions={definitions} blocks={blocks}
      slot={port?.target===focus.id?port.slot:0} choose={slot=>setPort({target:focus.id,slot})}
      change={next=>{setMessage('');change(next)}} inspect={inspect} widths={check.widths}/>}
    {(probe||live)&&<p className="text-muted-foreground">{l('Полосы показывают активации и градиенты относительно максимума каждой величины на этом шаге. Прочерк означает отсутствие замера.','Bars show activations and gradients relative to each metric’s peak across blocks. A dash means no sample.')}</p>}
    {!live&&<p className="text-muted-foreground">{analysis?l('Оценка весов FP32 и MAC за прямой проход.','Estimated FP32 weights and forward MACs.'):l('Нажмите Analyze architecture для расчёта форм, весов и MAC.','Analyze architecture to estimate shapes, weights and MACs.')}
      {probe&&l(' RMS и норма градиента получены на синтетической CPU-пробе.',' RMS and gradient norm from the synthetic CPU probe.')}</p>}
  </div>
}
