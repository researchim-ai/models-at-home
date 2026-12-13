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
