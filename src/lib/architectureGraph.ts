import {graphInputs, type BuilderBlock} from './builder'

export type Layout = Record<string,{x:number;y:number}>
export const isJoin = (type:string) => ['add','multiply','concat'].includes(type)

// The saved order is also the execution order. Never silently reorder concat inputs.
export function connectBlocks(blocks:BuilderBlock[], source:string, target:string, slot:number, ru=false) {
  const index = blocks.findIndex(b=>b.id===target)
  const block = blocks[index]
  if (!block || (source!=='input' && !blocks.slice(0,index).some(b=>b.id===source)))
    throw Error(ru?'Выберите выход более раннего блока. Циклы задаются через loop.':'Choose an earlier block. Use loop for recurrence.')
  if (source==='input' && !['token_embedding','positional_embedding'].includes(block.type))
    throw Error(ru?'Сначала добавьте эмбеддинг.':'Raw tokens need an embedding first.')
  if (source!=='input' && block.type==='token_embedding')
    throw Error(ru?'Для token_embedding нужны исходные токены.':'Token embedding requires raw tokens.')
  const inputs = [...graphInputs(blocks,index)]
  const limit = !isJoin(block.type) ? 1 : block.type==='multiply' ? 2 : Infinity
  if (!Number.isInteger(slot) || slot<0 || slot>inputs.length || slot>=limit)
    throw Error(ru?'Нет свободного входа.':'No available input.')
  if (inputs[slot]===source) return blocks
  if (inputs.includes(source)) throw Error(ru?'Вход уже подключён.':'Input already connected.')
  inputs[slot]=source
  return blocks.map(b=>b===block?{...b,inputs}:b)
}

export function autoLayout(blocks:BuilderBlock[]): Layout {
  const ranks = new Map([['input',0]])
  const layers = [['input']]
  for(const [i,block] of blocks.entries()){
    const depth=1+Math.max(...graphInputs(blocks,i).map(id=>ranks.get(id)??0))
    ranks.set(block.id,depth)
    ;(layers[depth]??=[]).push(block.id)
  }
  return Object.fromEntries(layers.flatMap((layer,row)=>layer.map((id,col)=>
    [id,{x:(col-(layer.length-1)/2)*258,y:row===0?0:100+(row-1)*206}])))
}

// Fast structural feedback only. Full validation and accounting stay on the backend.
export function inspectGraph(blocks:BuilderBlock[], hidden:number, ru=false){
  const issues = new Map<string,string>()
  const widths = new Map<string,number>()
  const used = new Set<string>()
  for(const [i,b] of blocks.entries()){
    const inputs=graphInputs(blocks,i)
    inputs.forEach(id=>used.add(id))
    const dims=inputs.map(id=>widths.get(id))
    const width=dims[0]
    const p=b.params
    const warn=(en:string,other:string)=>issues.set(b.id,ru?other:en)
    if(inputs.some(id=>id!=='input'&&!widths.has(id))) warn('Missing or later input','Нет входа или блок идёт позже')
    else if(new Set(inputs).size!==inputs.length) warn('Repeated input','Вход повторяется')
    else if(inputs.includes('input')&&!['token_embedding','positional_embedding'].includes(b.type)) warn('Embedding required','Нужен эмбеддинг')
    else if(b.type==='token_embedding' && width!=null) warn('Expected raw tokens','Нужны исходные токены')
    else if(!isJoin(b.type)&&inputs.length>1) warn('Only one input allowed','Нужен один вход')
    else if(isJoin(b.type)&&inputs.length<2) warn('Connect another branch','Подключите вторую ветку')
    else if(b.type==='multiply'&&inputs.length!==2) warn('Exactly two inputs required','Нужны ровно два входа')
    else if(['add','multiply'].includes(b.type)&&new Set(dims).size>1) warn('Widths differ','Разная ширина веток')
    else if(b.type==='linear'&&p.in_features!=null&&p.in_features!==width) warn('Wrong input width','Неверная ширина входа')
    else if(width && ['llama_block','causal_self_attention'].includes(b.type) && p.num_heads && width%Number(p.num_heads)!==0)
      warn('Width must divide evenly by heads','Ширина не кратна числу голов')
    let output=width??hidden
    if(b.type.endsWith('_embedding')) output=Number(p.hidden_size??hidden)
    else if(b.type==='concat') output=dims.reduce<number>((sum,n)=>sum+(n??0),0)
    else if(b.type==='causal_conv1d') output=Number(p.out_channels??output)
    else if(b.type==='linear'||b.type==='custom_op') output=Number(p.out_features??output)
    widths.set(b.id,output)
  }
  for(const b of blocks.slice(0,-1)) if(!used.has(b.id)&&!issues.has(b.id))
    issues.set(b.id,ru?'Выход не используется':'Unused output')
  return {issues,widths}
}

export function graphIssues(blocks:BuilderBlock[], hidden:number, ru=false) {
  return inspectGraph(blocks,hidden,ru).issues
}

// Insert immediately before the consumer. Only this slot changes, even when
// the source also feeds another branch or the consumer used an implicit input.
export function insertOnEdge(blocks:BuilderBlock[], target:string, slot:number, block:BuilderBlock) {
  const index=blocks.findIndex(b=>b.id===target)
  if(index<0 || blocks.length>=256 || blocks.some(b=>b.id===block.id)) return blocks
  const inputs=[...graphInputs(blocks,index)]
  const source=inputs[slot]
  if(!source || source==='input' || isJoin(block.type) || block.type.endsWith('_embedding')) return blocks
  inputs[slot]=block.id
  return [
    ...blocks.slice(0,index),
    {...block,inputs:[source]},
    {...blocks[index],inputs},
    ...blocks.slice(index+1),
  ]
}

export function reorderInput(blocks:BuilderBlock[], target:string, index:number, direction:-1|1) {
  const block=blocks.find(b=>b.id===target)
  if(!block?.inputs[index] || !block.inputs[index+direction]) return blocks
  const inputs=[...block.inputs]
  inputs.splice(index+direction,0,...inputs.splice(index,1))
  return blocks.map(b=>b===block?{...block,inputs}:b)
}

// A one-input block can be bypassed unless it would duplicate an operand.
// Materialize implicit edges before removal so fan-out stays intact.
export function bypassBlock(blocks:BuilderBlock[], id:string):BuilderBlock[]|null {
  const index=blocks.findIndex(b=>b.id===id)
  if(index<=0 || index===blocks.length-1) return null
  const sources=graphInputs(blocks,index)
  if(sources.length!==1 || sources[0]==='input') return null
  const result:BuilderBlock[]=[]
  let used=false
  for(const [i,block] of blocks.entries()){
    if(i===index) continue
    const inputs=graphInputs(blocks,i)
    if(!inputs.includes(id)){
      result.push(block)
      continue
    }
    if(inputs.includes(sources[0])) return null
    used=true
    result.push({...block,inputs:inputs.map(input=>input===id?sources[0]:input)})
  }
  return used?result:null
}
