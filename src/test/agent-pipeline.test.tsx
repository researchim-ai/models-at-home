import {afterEach,expect,it,vi} from 'vitest'
import {act,fireEvent,render,screen} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {api} from '@/api/client'
import {AgentPipeline} from '@/features/training/AgentPipeline'
import {useTrainingStore} from '@/stores/trainingStore'
import i18n from '@/i18n'

afterEach(()=>vi.restoreAllMocks())

it('queues the chosen mix without overwriting manual settings and shows measured benchmark scores',async()=>{
  await i18n.changeLanguage('en')
  const saved=useTrainingStore.getState()
  const cache=new QueryClient()
  const mix=['pickup','tracking'].map(scenario=>({scenario,count:16,validation:2}))
  const submit=vi.spyOn(api,'agentPipeline').mockResolvedValue({pipeline_id:'abcdef',jobs:['a','b','c']})
  vi.spyOn(api,'labQueue').mockImplementation(async()=>({
    enabled:true,resources:{free_ram_gib:40,gpus:[]},
    entries:submit.mock.calls.length ? [{
      id:'c',agent_stage:'benchmark',agent_pipeline:'abcdef',kind:'benchmarking',name:'test',
      payload:{},priority:0,resource:'cuda' as const,memory_gib:8,status:'completed',reason:'',run_id:'run',created_at:1,
    }]:[],
  }))
  vi.spyOn(api,'labJob').mockResolvedValue({
    run_id:'run',config:{},metrics:{status:'completed'},running:false,
    result:{rows:[{benchmark:'arc_challenge',metric:'acc',value:.5,samples:25}]},
  })
  try {
    saved.updateConfig({stage:'grpo',training_backend:'unsloth',gpu_ids:[1],base_model_path:'/local',max_steps:123})
    const view=render(<QueryClientProvider client={cache}><AgentPipeline seed={17} mix={mix.slice(0,1)}/></QueryClientProvider>)
    fireEvent.click(screen.getByText(/Automated training/))
    const button=await screen.findByRole('button',{name:'Start SFT and GRPO'})
    expect(button).toBeDisabled()
    view.rerender(<QueryClientProvider client={cache}><AgentPipeline seed={17} mix={mix}/></QueryClientProvider>)
    fireEvent.change(screen.getByLabelText('GRPO rounds'),{target:{value:'65'}})
    expect(button).toBeDisabled()
    fireEvent.change(screen.getByLabelText('GRPO rounds'),{target:{value:'4'}})
    fireEvent.click(screen.getByLabelText('HellaSwag'))
    fireEvent.click(screen.getByLabelText(/Fade demonstrations/))
    fireEvent.click(button)
    expect(await screen.findByText(/ARC Challenge · acc · 0.500/)).toBeInTheDocument()
    expect(submit).toHaveBeenCalledWith(expect.objectContaining({
      seed:17,mix,gpu:1,model_path:'/local',rounds:4,backend:'unsloth',fade:false,replay:true,tasks:['arc_challenge'],
    }))
    expect(useTrainingStore.getState().config.max_steps).toBe(123)
  } finally {
    act(()=>useTrainingStore.setState(saved))
    cache.clear()
  }
})
