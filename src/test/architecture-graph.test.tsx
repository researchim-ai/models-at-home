import {it,expect,vi} from 'vitest'
import {fireEvent,render,screen} from '@testing-library/react'
import {bypassBlock,connectBlocks,graphIssues,autoLayout,insertOnEdge,reorderInput} from '@/lib/architectureGraph'
import type {BuilderBlock} from '@/lib/builder'
import {ArchitectureGraph} from '@/components/builder/ArchitectureGraph'
import '@/i18n'

const blocks:BuilderBlock[]=[
  {id:'embed',type:'token_embedding',params:{},inputs:[]},
  {id:'a',type:'linear',params:{out_features:32},inputs:[]},
  {id:'b',type:'linear',params:{out_features:32},inputs:['embed']},
  {id:'out',type:'concat',params:{},inputs:['a','b']},
]

it('adds and replaces ports without silently reordering operands',()=>{
  const extended=connectBlocks(blocks,'embed','out',2)
  expect(extended[3].inputs).toEqual(['a','b','embed'])
  expect(connectBlocks(blocks,'embed','out',0)[3].inputs).toEqual(['embed','b'])
  expect(blocks[3].inputs).toEqual(['a','b'])
  expect(()=>connectBlocks(blocks,'b','out',0)).toThrow(/already/)
  expect(()=>connectBlocks(blocks,'b','a',0)).toThrow(/earlier/)
  expect(()=>connectBlocks(blocks,'input','a',0)).toThrow(/embedding/)
  expect(()=>connectBlocks(blocks,'a','b',1)).toThrow(/available/)
  expect(autoLayout(blocks).a.y).toEqual(autoLayout(blocks).b.y)
})

it('identifies dead ends, invalid joins and width mismatches before analysis',()=>{
  expect(graphIssues(blocks,64).size).toBe(0)
  const sum=blocks.map(b=>b.id==='out'?{...b,type:'add'}:b)
  const bad=connectBlocks(sum,'embed','out',0)
  expect(graphIssues(bad,64).get('out')).toMatch(/Widths/)
  expect(graphIssues(bad,64).get('a')).toMatch(/Unused/)
  const product=blocks.map(b=>b.id==='out'?{...b,type:'multiply'}:b)
  expect(()=>connectBlocks(product,'embed','out',2)).toThrow(/available/)
})

it('displays measured values on the captured topology without editing controls',()=>{
  render(<ArchitectureGraph blocks={blocks} live={{step:20,device:'cpu',gradient_stage:'after clip',note:'',
    blocks:[{path:'a',type:'linear',shape:[2,8,32],rms:2,std:1,finite_fraction:1,sampled_values:64,gradient_rms_sampled:0.03,parameters_without_grad:0}]}}/>)
  expect(screen.getByText('RMS 2 · ∇ RMS 0.03')).toBeInTheDocument()
  expect(screen.getByText('2×8×32')).toBeInTheDocument()
  expect(screen.queryByRole('button',{name:'Inspect a'})).toBeNull()
})

it('removes just the selected input and preserves undo state',()=>{
  const change=vi.fn()
  render(<ArchitectureGraph blocks={blocks} selected="out" change={change}/>)
  fireEvent.click(screen.getByRole('button',{name:/^(Remove input|Убрать вход) a$/}))
  expect(change.mock.calls[0][0][3].inputs).toEqual(['b'])
  expect(blocks[3].inputs).toEqual(['a','b'])
})

it('inserts on one chosen wire without rewiring any other consumer',()=>{
  const inserted={id:'extra',type:'rmsnorm',inputs:[],params:{}}
  const next=insertOnEdge(blocks,'out',1,inserted)
  expect(next[3].inputs).toEqual(['b'])
  expect(next[4].inputs).toEqual(['a','extra'])
  expect(next[2]).toBe(blocks[2])
  const implicit=insertOnEdge(blocks,'a',0,inserted)
  expect(implicit[1].inputs).toEqual(['embed'])
  expect(implicit[2].inputs).toEqual(['extra'])
  expect(implicit[3].inputs).toEqual(['embed'])
  expect(insertOnEdge(blocks,'embed',0,inserted)).toBe(blocks)
  expect(reorderInput(next,'out',1,-1)[4].inputs).toEqual(['extra','a'])
  expect(next[4].inputs).toEqual(['a','extra'])
})

it('projects only the selected branch to match the other operand',()=>{
  const change=vi.fn()
  const spec=blocks.map(b=>b.id==='out'?{...b,type:'add'}:b.id==='a'?{...b,params:{out_features:16}}:b)
  render(<ArchitectureGraph blocks={spec} selected="out" change={change}/>)
  fireEvent.click(screen.getByRole('button',{name:/Linear 16 → 32/}))
  const next=change.mock.calls[0][0]
  expect(next[3]).toMatchObject({type:'linear',params:{in_features:16,out_features:32},inputs:['a']})
  expect(graphIssues(next,512).size).toEqual(0)
})

it('bypasses a shared block across explicit and implicit paths without duplicating operands',()=>{
  const shared=[blocks[0],blocks[1],{...blocks[2],inputs:[]},blocks[3]]
  const next=bypassBlock(shared,'a')!
  expect(next[1].inputs).toEqual(['embed'])
  expect(next[2].inputs).toEqual(['embed','b'])
  expect(bypassBlock(next,'b')).toBeNull()
  expect(bypassBlock(shared,'embed')).toBeNull()
  expect(bypassBlock(shared,'out')).toBeNull()
  expect(shared[2].inputs).toEqual([])
})
