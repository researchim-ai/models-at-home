import {fireEvent,render,screen,waitFor} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {MemoryRouter,Routes,Route} from 'react-router-dom'
import {beforeEach,afterEach,it,expect,vi} from 'vitest'
import {DatasetLibrary} from '@/components/environments/DatasetLibrary'
import {OpenEnvControls} from '@/components/environments/OpenEnvControls'
import {api} from '@/api/client'
import i18n from '@/i18n'
import type {AgentDataJob,AgentDataConfig} from '@/api/agent-data-types'
const result={target:'llm' as const,train_path:'/prepared/train.jsonl',validation_path:'',counts:{train:3,validation:0},scanned:3,invalid:0,filtered:0,diagnostics:[],preview:[],revision:'sha',notes:'test'}
function run(id:string):AgentDataJob{return {run_id:id,config:{mode:'hub',dataset_id:id} as AgentDataConfig,metrics:{status:'completed'},running:false,result}}
let client:QueryClient
beforeEach(async()=>{
 await i18n.changeLanguage('en');client=new QueryClient({defaultOptions:{queries:{retry:false}}})
 vi.spyOn(api,'agentDataJobs').mockResolvedValue({runs:[run('a'),run('b')]})
 vi.spyOn(api,'agentDatasetPage').mockResolvedValue({rows:[{index:0,preview:{prompt:'Question','response':'Answer'},characters:5000,shortened:true}],next_offset:10,has_more:true,scanned:10,counts:{train:3,validation:0}})
 vi.spyOn(api,'agentDatasetRecord').mockResolvedValue({index:0,record:{prompt:'Question',response:'full answer',dataset_lineage:[{run_id:'a'}]}})
 vi.spyOn(api,'mergeAgentDatasets').mockResolvedValue({run_id:'combined'})
 vi.spyOn(api,'agentDataJob').mockResolvedValue({...run('combined'),config:{mode:'merge',name:'My dataset'} as AgentDataConfig})
 vi.spyOn(api,'openEnvRuntime').mockResolvedValue({ready:true,running:false,status:'ready',python:'/runtime/python'})
 vi.spyOn(api,'agentGenerationConnections').mockResolvedValue({connections:[]})
 vi.spyOn(api,'installOpenEnvRuntime').mockResolvedValue({success:true})
})
afterEach(()=>{client.clear();vi.restoreAllMocks()})
function mount(){render(<QueryClientProvider client={client}><MemoryRouter><Routes><Route path="/" element={<DatasetLibrary/>}/></Routes></MemoryRouter></QueryClientProvider>)}
it('merges selected sources with a split policy and opens the result',async()=>{
 mount();const first=await screen.findByRole('checkbox',{name:'Include a a'})
 fireEvent.click(first);fireEvent.click(screen.getByRole('checkbox',{name:'Include b b'}))
 fireEvent.change(screen.getByLabelText('Combined dataset name'),{target:{value:'My dataset'}})
 fireEvent.click(screen.getByRole('button',{name:'Combine datasets'}))
 await waitFor(()=>expect(api.mergeAgentDatasets).toHaveBeenCalledWith(expect.objectContaining({name:'My dataset',source_runs:['a','b'],split_policy:'preserve'})))
 fireEvent.click(await screen.findByRole('button',{name:'Browse combined dataset'}))
 await waitFor(()=>expect(api.agentDatasetPage).toHaveBeenCalledWith('combined','train',0,''))
})
it('browses full records, searches and advances without changing stored examples',async()=>{
 mount();await screen.findByText('Question')
 fireEvent.click(screen.getByRole('button',{name:'Full record'}))
 await screen.findByText(/full answer/)
 fireEvent.change(screen.getByLabelText('Search dataset records'),{target:{value:'needle'}})
 fireEvent.click(screen.getByRole('button',{name:'Search'}))
 await waitFor(()=>expect(api.agentDatasetPage).toHaveBeenCalledWith('a','train',0,'needle'))
 await waitFor(()=>expect(screen.getByRole('button',{name:'Next page'})).toBeEnabled())
 fireEvent.click(screen.getByRole('button',{name:'Next page'}))
 await waitFor(()=>expect(api.agentDatasetPage).toHaveBeenCalledWith('a','train',10,'needle'))
})
it('blocks incompatible formats before starting a merge',async()=>{
 vi.mocked(api.agentDataJobs).mockResolvedValue({runs:[run('a'),{...run('b'),result:{...result,target:'vlm'}}]})
 mount();fireEvent.click(await screen.findByRole('checkbox',{name:'Include a a'}));fireEvent.click(screen.getByRole('checkbox',{name:'Include b b'}))
 expect(screen.getByRole('button',{name:'Combine datasets'})).toBeDisabled()
 expect(screen.getByRole('alert')).toHaveTextContent('separately')
})
it('configures a Docker environment and invokes its isolated installer',async()=>{
 const update=vi.fn()
 const config={mode:'generate',generator:'openenv',openenv_demo:false,openenv_docker:false,policy_mode:'model',policy_url:'http://127.0.0.1:9000/v1',policy_model:'local',keep_winners_only:true,rollout_steps:4} as AgentDataConfig
 render(<QueryClientProvider client={client}><OpenEnvControls config={config} update={update}/></QueryClientProvider>)
 fireEvent.click(await screen.findByRole('checkbox',{name:'Launch official OpenEnv Docker image'}))
 expect(update).toHaveBeenCalledWith(expect.objectContaining({openenv_docker:true,environment_repo:'openenv/echo_env'}))
 fireEvent.click(screen.getByRole('button',{name:'Install / repair OpenEnv runtime'}))
 await waitFor(()=>expect(api.installOpenEnvRuntime).toHaveBeenCalledTimes(1))
})

it('browses and combines RL tasks without showing an SFT training action',async()=>{
 vi.mocked(api.agentDataJobs).mockResolvedValue({runs:[{...run('tasks'),result:{...result,target:'tasks'}}]})
 vi.mocked(api.agentDatasetPage).mockResolvedValue({rows:[{index:0,preview:{prompt:'Solve a task',has_task:true,response:'RL task specification'},characters:600,shortened:false}],next_offset:1,has_more:false,scanned:1,counts:{train:1,validation:0}})
 mount();await screen.findByText('Solve a task')
 expect(screen.getByText('RL task · no assistant completion')).toBeInTheDocument()
 expect(screen.queryByRole('button',{name:'Use dataset for LLM SFT'})).not.toBeInTheDocument()
 expect(screen.queryByRole('button',{name:'Use dataset for VLM SFT'})).not.toBeInTheDocument()
 expect(screen.getByRole('button',{name:'Select all TASKS'})).toBeEnabled()
})


it('hands a combined task pool to model generation',async()=>{
 vi.mocked(api.agentDataJobs).mockResolvedValue({runs:[{...run('pool'),result:{...result,target:'tasks',task_capabilities:{native_candidates:true,native_verified:true,modalities:['llm']}}}]})
 const generate=vi.fn()
 render(<QueryClientProvider client={client}><MemoryRouter><DatasetLibrary onGenerateTasks={generate}/></MemoryRouter></QueryClientProvider>)
 fireEvent.click(await screen.findByRole('button',{name:'Generate from this task pool'}))
 expect(generate).toHaveBeenCalledWith('pool')
})
