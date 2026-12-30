import {fireEvent,render,screen,waitFor} from '@testing-library/react'
import {it,expect,vi,afterEach} from 'vitest'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import i18n from '@/i18n'
import {api} from '@/api/client'
import {PipelineDownload,PolicySelect,RewardSelect} from '@/features/training'

afterEach(()=>{vi.restoreAllMocks();vi.unstubAllGlobals()})

it('offers registered extensions, applies their defaults and disables incompatible workers',async()=>{
  await i18n.changeLanguage('en')
  const defaults={grpo_clip_eps_high:.3,grpo_kl_weight:.1}
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([{id:'demo',label:'New policy',native_only:true,
    description:'Example',description_ru:'Пример',text_defaults:defaults}])
  const pick=vi.fn(),client=new QueryClient()
  const view=(native:boolean)=><QueryClientProvider client={client}>
    <PolicySelect value="demo" label="Policy" onChange={pick} native={native}/>
  </QueryClientProvider>
  const {rerender}=render(view(false))
  expect(await screen.findByRole('option',{name:'New policy'})).toBeDisabled()
  rerender(view(true))
  fireEvent.change(screen.getByLabelText('Policy'),{target:{value:'demo'}})
  expect(pick).toHaveBeenCalledWith('demo',defaults)
  client.clear()
})

it('exports the current pipeline without launching training',async()=>{
  await i18n.changeLanguage('en')
  const start=vi.spyOn(api,'startTraining')
  const create=vi.spyOn(api,'pipelineNotebook').mockResolvedValue({nbformat:4,nbformat_minor:5,
    metadata:{studio:{objective:'rank_grpo'}},cells:[{cell_type:'code',source:'print(1)',metadata:{}}]})
  vi.stubGlobal('URL',Object.assign(class extends URL {},{createObjectURL:()=> 'blob:test',revokeObjectURL:vi.fn()}))
  let filename=''
  const click=vi.spyOn(HTMLAnchorElement.prototype,'click').mockImplementation(function(this:HTMLAnchorElement){
    filename=this.download
  })
  const config={stage:'grpo',grpo_algorithm:'rank_grpo',max_steps:123}
  render(<PipelineDownload kind="llm" config={config} disabled={false}/>)
  fireEvent.click(screen.getByRole('button',{name:'Download .ipynb'}))
  await waitFor(()=>expect(click).toHaveBeenCalledOnce())
  expect(create).toHaveBeenCalledWith('llm',config)
  expect(filename).toBe('studio-llm-rank_grpo.ipynb')
  fireEvent.click(screen.getByText('Export · Check only'))
  fireEvent.click(screen.getByLabelText(/Run the experiment/))
  fireEvent.click(screen.getByLabelText(/Embed data and images/))
  fireEvent.click(screen.getByRole('button',{name:'Download .ipynb'}))
  await waitFor(()=>expect(click).toHaveBeenCalledTimes(2))
  expect(create).toHaveBeenLastCalledWith('llm',config,{run_all:true,include_data:true})
  expect(filename).toBe('studio-llm-rank_grpo-run.ipynb')
  expect(start).not.toHaveBeenCalled()
})

it('uses the reward catalog for each modality and disables native-only rewards on legacy workers', async () => {
  const load = vi.spyOn(api, 'trainingRewards').mockResolvedValue([
    { id: 'token_f1', label: 'Token F1', native_only: true, api_only: false },
  ])
  const client = new QueryClient()
  const pick = vi.fn()
  const view = (kind: 'llm' | 'vlm') => <QueryClientProvider client={client}>
    <RewardSelect kind={kind} value="exact_match" native={kind === 'vlm'} onChange={pick} />
  </QueryClientProvider>
  const { rerender } = render(view('llm'))
  expect(await screen.findByRole('option', { name: 'Token F1' })).toBeDisabled()
  rerender(view('vlm'))
  expect(await screen.findByRole('option', { name: 'Token F1' })).toBeEnabled()
  fireEvent.change(screen.getByLabelText('VLM GRPO reward'), { target: { value: 'token_f1' } })
  expect(pick).toHaveBeenCalledWith('token_f1')
  expect(load).toHaveBeenCalledWith('llm')
  expect(load).toHaveBeenCalledWith('vlm')
  client.clear()
})

it('configures NGU retries and distinguishes recovered tasks from total solved', async () => {
  const {NGUPanel,NGUMetrics} = await import('@/features/training/NGUPanel')
  await i18n.changeLanguage('en')
  const change = vi.fn()
  render(<><NGUPanel groupSize={4} maxTokens={128} settings={{ngu_max_rounds:6}} change={change}/>
    <NGUMetrics data={{solved:7,recovered:3,retries:4,waiting:1,expired:2,tokens:128,
      exhausted:0,attempts:4,uniform:0,abandoned:0}}/></>)
  expect(screen.getByText(/3072 tokens per task/)).toBeInTheDocument()
  expect(screen.getByLabelText('Rounds per task')).toHaveValue(6)
  fireEvent.change(screen.getByLabelText('Success threshold'),{target:{value:'0.75'}})
  expect(change).toHaveBeenCalledWith({ngu_threshold:.75})
  expect(screen.getByText('Solved after retries').nextSibling).toHaveTextContent('3')
})

it('separates greedy evaluation scores from training rollout costs', async () => {
  await i18n.changeLanguage('en')
  const {PolicyReport} = await import('@/features/training/PolicyEvaluation')
  const point = {step:0,count:4,passed:2,threshold:.5,tokens:17,seconds:1,reward:.375}
  render(<PolicyReport metrics={{policy_stats:{history:[point],best:point,
    groups:2,uniform:1,responses:8,tokens:128,at_limit:2}} as import('@/api/types').MetricsSnapshot}/>)
  expect(screen.getByText('2 / 4')).toBeInTheDocument()
  expect(screen.getByText(/128 tokens/)).toHaveTextContent('25.0%')
  expect(screen.getByText(/50.0% of generated groups/)).toBeInTheDocument()
})

import { PolicyReport } from '@/features/training/PolicyEvaluation'
import { ComparisonResults } from '@/features/training/PolicyComparison'
import type { MetricsSnapshot } from '@/api/types'

it('reports lookup hits, best weights and a dominant reward term', async () => {
  await i18n.changeLanguage('en')
  const metrics: MetricsSnapshot = {step:2, timestamp:0, learning_rate:null, loss:null, stop_reason:'early_stopping', policy_stats:{
    lookups:3, hits:2, stalled:4, best_path:'run/best-step-1',
    train_terms:{
      format:{n:2, mean:1, absolute:1, nonzero:2},
      answer:{n:2, mean:0, absolute:0, nonzero:0},
    },
  }}
  render(<PolicyReport metrics={metrics}/>)
  expect(screen.getByText(/keys found 2 \/ 3/)).toBeInTheDocument()
  expect(screen.getByDisplayValue('run/best-step-1')).toBeInTheDocument()
  fireEvent.click(screen.getByText(/Reward breakdown · training/))
  expect(screen.getByText(/over 90%/)).toBeVisible()
})

it('warns when comparison protocol or spent tokens differ', async () => {
  await i18n.changeLanguage('en')
  const history = [{step:0,count:1,passed:0,threshold:1,tokens:2,seconds:1,reward:0}]
  render(<ComparisonResults a={{protocol:'a',tokens:100,history}} b={{protocol:'b',tokens:90,history}}/>)
  expect(screen.getByText(/Scores may not be comparable/)).toBeVisible()
  expect(screen.getByText(/Token counts differ/)).toBeVisible()
})

it('pairs validation rows only for a matching protocol and filters regressions', async () => {
  await i18n.changeLanguage('en')
  const history = [{step:3,count:2,passed:1,threshold:.5,tokens:2,seconds:1,reward:.5}]
  const a = {protocol:'same',history,latest_cases:[
    {task:'Warehouse',reward:1,passed:true,tokens:20},
    {task:'Inventory',reward:0,passed:false,tokens:7},
  ]}
  const b = {protocol:'other',history,latest_cases:[
    {task:'Warehouse',reward:0,passed:false,tokens:22,tools:['ACT-'],eligible:false,answered:true},
    {task:'Inventory',reward:1,passed:true,tokens:30},
  ]}
  const view = render(<ComparisonResults a={a} b={b}/>)
  expect(screen.queryByText(/By example/)).not.toBeInTheDocument()
  view.rerender(<ComparisonResults a={a} b={{...b,protocol:'same'}}/>)
  fireEvent.click(screen.getByText('By example · B only 1 · A only 1'))
  fireEvent.change(await screen.findByLabelText('Outcome'),{target:{value:'lost'}})
  expect(screen.getByText('#1 Warehouse')).toBeVisible()
  expect(screen.queryByText('#2 Inventory')).not.toBeInTheDocument()
  expect(screen.getByText(/ACT ×/)).toBeVisible()
  expect(screen.getByText(/Required actions missing/)).toBeVisible()
})
