import {fireEvent,render,screen,waitFor} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {MemoryRouter,Routes,Route} from 'react-router-dom'
import {beforeEach,afterEach,it,expect,vi} from 'vitest'
import {Environments} from '@/pages/Environments'
import {api} from '@/api/client'
import i18n from '@/i18n'
import {useTrainingStore} from '@/stores/trainingStore'
import {useAgentDataHandoff} from '@/stores/agentDataHandoff'
import type {AgentDataCatalog,AgentDataResult} from '@/api/agent-data-types'
const catalog:AgentDataCatalog={datasets:[
 {id:'smol-smoltalk',name:'Smol-SmolTalk',category:'instruction',source:'https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk',description:'Chat data',target:'llm',license:'upstream',repo:'HuggingFaceTB/smol-smoltalk',subset:'default',split:'train'},
 {id:'code',name:'Coding data',category:'coding',source:'https://example.com',description:'Code SFT',target:'llm',license:'MIT',repo:'example/code',subset:'default',split:'train'},
 {id:'vision',name:'Chart QA',category:'vision',source:'https://example.com',description:'Visual questions',target:'vlm',license:'upstream',repo:'example/vision',subset:'default',split:'train'},
],generators:[{id:'arithmetic',name:'Arithmetic',category:'reasoning',source:'',description:'Verified answers'},{id:'reasoning-core',name:'Reasoning Core',category:'reasoning',source:'https://github.com/sileod/reasoning-core',description:'Procedural code tasks'},{id:'textarena',name:'TextArena',category:'agents',source:'https://github.com/TextArena/TextArena',description:'Interactive games'}],frameworks:[{id:'nemo',name:'NeMo Gym',category:'agents',source:'https://docs.nvidia.com/nemo/gym',description:'Agent environments',integration:'Import JSONL; external runtime'}],reasoning_gym_available:false,providers:[{id:'reasoning-core',available:true,version:'0.5.0',error:null},{id:'textarena',available:true,version:'0.7.4',error:null}],core_tasks:['graph_pathfinding','code_analysis'],textarena_games:['TicTacToe-v0','Nim-v0','ConnectFour-v0'],python:'/isolated/python'}
const result:AgentDataResult={target:'llm',train_path:'/data/agent/train.jsonl',validation_path:'/data/agent/validation.jsonl',counts:{train:18,validation:2},scanned:20,invalid:0,filtered:0,diagnostics:[],preview:[{prompt:'Compute 2+2',response:'4'}],revision:null,notes:'Offline SFT'}
let client:QueryClient
beforeEach(async()=>{
 await i18n.changeLanguage('en');useAgentDataHandoff.getState().clear()
 vi.spyOn(api,'agentDataCatalog').mockResolvedValue(catalog)
 vi.spyOn(api,'agentDataJobs').mockResolvedValue({runs:[]})
 vi.spyOn(api,'prepareAgentData').mockResolvedValue({run_id:'agentdata_test'})
 vi.spyOn(api,'agentDataJob').mockResolvedValue({run_id:'agentdata_test',config:{} as never,metrics:{status:'completed',scanned:20},running:false,result})
 client=new QueryClient({defaultOptions:{queries:{retry:false}}})
})
afterEach(()=>{client.clear();vi.restoreAllMocks()})
function mount(){render(<QueryClientProvider client={client}><MemoryRouter initialEntries={['/environments']}><Routes><Route path="/environments" element={<Environments/>}/><Route path="/" element={<div>LLM target</div>}/><Route path="/vlm" element={<div>VLM target</div>}/></Routes></MemoryRouter></QueryClientProvider>)}
it('opens agent/LLM/VLM resources first and filters coding datasets',async()=>{
 mount();await screen.findByRole('heading',{name:'Coding data'})
 expect(screen.getByRole('tab',{name:'Agents, LLM & VLM'})).toHaveAttribute('aria-selected','true')
 expect(screen.queryByRole('button',{name:'Check connection'})).not.toBeInTheDocument()
 fireEvent.change(screen.getByLabelText('Dataset category'),{target:{value:'coding'}})
 expect(screen.getByRole('heading',{name:'Coding data'})).toBeInTheDocument()
 expect(screen.queryByText('Chat data')).not.toBeInTheDocument()
 expect(screen.getByRole('link',{name:'NeMo Gym'})).toBeInTheDocument()
})
it('generates a bounded sample and hands its exact path to LLM SFT',async()=>{
 mount();await screen.findByRole('heading',{name:'Coding data'})
 fireEvent.change(screen.getByLabelText('Agent data mode'),{target:{value:'generate'}})
 fireEvent.change(screen.getByLabelText('Agent source rows'),{target:{value:'20'}})
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenCalledWith(expect.objectContaining({mode:'generate',generator:'arithmetic',limit:20})))
 fireEvent.click(await screen.findByRole('button',{name:'Use for LLM SFT'}))
 expect(screen.getByText('LLM target')).toBeInTheDocument()
 expect(useTrainingStore.getState().config).toEqual(expect.objectContaining({stage:'sft',dataset_path:'/data/agent/train.jsonl',sft_data_format:'chat'}))
})
it('imports nested rollout fields and hands visual data to VLM',async()=>{
 vi.mocked(api.agentDataJob).mockResolvedValue({run_id:'agentdata_test',config:{} as never,metrics:{status:'completed'},running:false,result:{...result,target:'vlm'}})
 mount();await screen.findByRole('heading',{name:'Coding data'})
 fireEvent.change(screen.getByLabelText('Agent data mode'),{target:{value:'import'}})
 fireEvent.change(screen.getByLabelText('Import target'),{target:{value:'vlm'}})
 fireEvent.change(screen.getByLabelText('Agent JSONL path'),{target:{value:'/exports/rollouts.jsonl'}})
 fireEvent.change(screen.getByLabelText('response_field'),{target:{value:'response.output.0.text'}})
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenCalledWith(expect.objectContaining({mode:'import',target:'vlm',local_path:'/exports/rollouts.jsonl',response_field:'response.output.0.text'})))
 fireEvent.click(await screen.findByRole('button',{name:'Use for VLM SFT'}))
 expect(useAgentDataHandoff.getState().vlmPath).toBe('/data/agent/train.jsonl')
 expect(screen.getByText('VLM target')).toBeInTheDocument()
})
it('preserves preference export without offering an incompatible SFT handoff',async()=>{
 vi.mocked(api.agentDataJob).mockResolvedValue({run_id:'agentdata_test',config:{} as never,metrics:{status:'completed'},running:false,result:{...result,target:'preferences'}})
 mount();await screen.findByRole('heading',{name:'Coding data'});fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 expect(await screen.findByText(/Chosen\/rejected pairs are preserved/)).toBeInTheDocument()
 expect(screen.queryByRole('button',{name:'Use for LLM SFT'})).not.toBeInTheDocument()
})


it('configures an actual provider from the dedicated generation tab',async()=>{
 mount();await screen.findByRole('heading',{name:'Coding data'})
 fireEvent.click(screen.getByRole('tab',{name:'Generate in environments'}))
 await screen.findByRole('heading',{name:'Reasoning Core'})
 fireEvent.change(screen.getByLabelText('Task generator'),{target:{value:'reasoning-core'}})
 fireEvent.change(screen.getByLabelText('Reasoning Core task'),{target:{value:'code_analysis'}})
 fireEvent.change(screen.getByLabelText('Generator difficulty'),{target:{value:'2'}})
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenCalledWith(expect.objectContaining({mode:'generate',generator:'reasoning-core',core_task:'code_analysis',difficulty:2})))
})

it('requires a model name for interactive model rollouts and sends the turn budget',async()=>{
 mount();await screen.findByRole('heading',{name:'Coding data'})
 fireEvent.click(screen.getByRole('tab',{name:'Generate in environments'}))
 await screen.findByRole('heading',{name:'TextArena'})
 fireEvent.change(screen.getByLabelText('Task generator'),{target:{value:'textarena'}})
 fireEvent.change(screen.getByLabelText('TextArena game'),{target:{value:'Nim-v0'}})
 expect(screen.getByRole('button',{name:'Start preparation'})).toBeDisabled()
 fireEvent.change(screen.getByLabelText('Policy model'),{target:{value:'my-local-model'}})
 expect(screen.getByRole('button',{name:'Start preparation'})).toBeEnabled()
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenCalledWith(expect.objectContaining({generator:'textarena',policy_mode:'model',textarena_game:'Nim-v0',policy_model:'my-local-model',limit:10,rollout_steps:48,keep_winners_only:true})))
})

it('filters public traces and sends reasoning policy, revision, offset and large-sample budget',async()=>{
 vi.mocked(api.agentDataCatalog).mockResolvedValue({...catalog,datasets:[...catalog.datasets,{...catalog.datasets[0],id:'trace',name:'Large public traces',category:'reasoning',teacher:'Public teacher',scale:'1M conversations',has_traces:true}]})
 mount();await screen.findByRole('heading',{name:'Large public traces'})
 fireEvent.change(screen.getByLabelText('Dataset category'),{target:{value:'traces'}})
 expect(screen.queryByRole('heading',{name:'Coding data'})).not.toBeInTheDocument()
 fireEvent.click(screen.getByRole('button',{name:'Prepare sample'}))
 fireEvent.change(screen.getByLabelText('Reasoning trace export'),{target:{value:'answer_only'}})
 fireEvent.change(screen.getByLabelText('Source row offset'),{target:{value:'100'}})
 fireEvent.change(screen.getByLabelText('Source revision SHA'),{target:{value:'a'.repeat(40)}})
 fireEvent.change(screen.getByLabelText('Export budget MiB'),{target:{value:'1024'}})
 fireEvent.change(screen.getByLabelText('Agent source rows'),{target:{value:'25000'}})
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenCalledWith(expect.objectContaining({dataset_id:'trace',trace_mode:'answer_only',source_offset:100,source_revision:'a'.repeat(40),limit:25000,max_export_mb:1024})))
})

it('shows the source success filter for a supported SWE collection and sends its choice',async()=>{
 vi.mocked(api.agentDataCatalog).mockResolvedValue({...catalog,datasets:[{...catalog.datasets[0],id:'open-swe-v2',name:'Open-SWE v2',category:'agents',has_traces:true,supports_success_filter:true}]})
 mount();await screen.findByRole('heading',{name:'Open-SWE v2'})
 fireEvent.click(screen.getByRole('button',{name:'Prepare sample'}))
 const filter=screen.getByRole('checkbox',{name:'Successful source runs only'})
 expect(filter).toBeChecked();fireEvent.click(filter)
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenCalledWith(expect.objectContaining({dataset_id:'open-swe-v2',successful_only:false})))
})

it('keeps MiMo RL tasks out of SFT and connects their file to a collector',async()=>{
 vi.mocked(api.agentDataCatalog).mockResolvedValue({...catalog,datasets:[{...catalog.datasets[0],id:'mimo-rl-code',name:'MiMo RL code tasks',category:'tasks',schema:'mimo_tasks',target:'tasks',has_traces:false}],generators:[...catalog.generators,{id:'external',name:'Installed collector',category:'agents',source:'',description:'Managed bridge'}]})
 vi.mocked(api.agentDataJob).mockResolvedValue({run_id:'agentdata_test',config:{} as never,metrics:{status:'completed'},running:false,result:{...result,target:'tasks',preview:[{prompt:'Fix bug',task_metadata:{completion_available:false}}]}})
 vi.spyOn(api,'agentGenerationConnections').mockResolvedValue({connections:[]})
 vi.spyOn(api,'agentDataLogs').mockResolvedValue({stdout:'',stderr:''})
 mount();await screen.findByRole('heading',{name:'MiMo RL code tasks'})
 fireEvent.change(screen.getByLabelText('Dataset category'),{target:{value:'tasks'}})
 fireEvent.click(screen.getByRole('button',{name:'Prepare sample'}))
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await screen.findByText(/These are RL tasks with environment\/verifier/)
 expect(screen.queryByRole('button',{name:'Use for LLM SFT'})).not.toBeInTheDocument()
 expect(screen.queryByRole('button',{name:'Use for VLM SFT'})).not.toBeInTheDocument()
 fireEvent.click(screen.getByRole('button',{name:'Configure trajectory collection from these tasks'}))
 expect(await screen.findByText(/RL task pool is supplied through/)).toHaveTextContent('agentdata_test')
})


it('shows terminal training sources in a dedicated filter and sends the selected preset',async()=>{
 vi.mocked(api.agentDataCatalog).mockResolvedValue({...catalog,datasets:[...catalog.datasets,{...catalog.datasets[0],id:'nemotron-terminal-skill-based-easy',name:'Nemotron terminal skills',category:'terminal',has_traces:true}]})
 mount();await screen.findByRole('heading',{name:'Nemotron terminal skills'})
 fireEvent.change(screen.getByLabelText('Dataset category'),{target:{value:'terminal'}})
 expect(screen.queryByRole('heading',{name:'Coding data'})).not.toBeInTheDocument()
 fireEvent.click(screen.getByRole('button',{name:'Prepare sample'}))
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenCalledWith(expect.objectContaining({mode:'hub',dataset_id:'nemotron-terminal-skill-based-easy'})))
})


it('generates multiple model candidates from a prepared RL pool',async()=>{
 const poolResult={...result,target:'tasks' as const,task_capabilities:{native_candidates:true,native_verified:true,modalities:['llm']}}
 vi.mocked(api.agentDataCatalog).mockResolvedValue({...catalog,datasets:[{...catalog.datasets[0],id:'rl-gsm8k',name:'GSM8K RL tasks',category:'tasks',rl_source:true,target:'tasks'}],generators:[...catalog.generators,{id:'rl-tasks',name:'RL task pools',category:'tasks',source:'',description:'Generate candidates'}]})
 vi.mocked(api.agentDataJobs).mockResolvedValue({runs:[{run_id:'agentdata_test',config:{dataset_id:'rl-gsm8k'} as never,metrics:{status:'completed'},running:false,result:poolResult}]})
 vi.mocked(api.agentDataJob).mockResolvedValue({run_id:'agentdata_test',config:{} as never,metrics:{status:'completed'},running:false,result:poolResult})
 mount();await screen.findByRole('heading',{name:'GSM8K RL tasks'})
 fireEvent.change(screen.getByLabelText('Dataset category'),{target:{value:'rl'}})
 fireEvent.click(screen.getByRole('button',{name:'Prepare sample'}));fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 fireEvent.click(await screen.findByRole('button',{name:'Generate model responses'}))
 expect(screen.getByRole('button',{name:'Start preparation'})).toBeDisabled()
 fireEvent.change(screen.getByLabelText('RL policy model'),{target:{value:'my-policy'}})
 fireEvent.change(screen.getByLabelText('RL candidates per task'),{target:{value:'3'}})
 fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await waitFor(()=>expect(api.prepareAgentData).toHaveBeenLastCalledWith(expect.objectContaining({generator:'rl-tasks',task_source_run:'agentdata_test',policy_model:'my-policy',rl_candidates_per_task:3,rl_generation_mode:'verified'})))
})

it('keeps raw-only RL runs out of empty SFT handoffs',async()=>{
 vi.spyOn(api,'agentDataLogs').mockResolvedValue({stdout:'',stderr:''})
 vi.spyOn(api,'rlCandidateRecords').mockResolvedValue({rows:[{index:0,record:{messages:[{role:'assistant',content:'incorrect candidate'}],environment_metadata:{reward:0,reward_method:'answer_mismatch',model:'fixture'}}}],has_more:false,next_offset:1})
 vi.mocked(api.agentDataJob).mockResolvedValue({run_id:'agentdata_test',config:{generator:'rl-tasks'} as never,metrics:{status:'completed'},running:false,result:{...result,raw_only:true,counts:{train:0,validation:0}}})
 mount();await screen.findByRole('heading',{name:'Coding data'});fireEvent.click(screen.getByRole('button',{name:'Start preparation'}))
 await screen.findByText(/Collection completed, but no example passed/)
 expect(screen.queryByRole('button',{name:'Use for LLM SFT'})).not.toBeInTheDocument()
 fireEvent.click(screen.getByText('All candidates: responses and scores'))
 await screen.findByText('incorrect candidate')
 expect(screen.getByText(/answer_mismatch/)).toBeInTheDocument()
})

it('uses the same Never Give Up settings for export, probe and training', async () => {
  vi.spyOn(api,'environmentCatalog').mockResolvedValue({adapters:[],gym_examples:[]})
  vi.spyOn(api,'environmentConnections').mockResolvedValue({connections:[]})
  vi.spyOn(api,'environmentJobs').mockResolvedValue({runs:[]})
  vi.spyOn(api,'probeEnvironment').mockResolvedValue({ready:true,state_dim:4})
  vi.spyOn(api,'nguNotebook').mockRejectedValue(new Error('Export test'))
  vi.spyOn(api,'collectEnvironment').mockRejectedValue(new Error('Training test'))
  mount()
  fireEvent.click(await screen.findByRole('tab',{name:/Simulators/}))
  fireEvent.change(await screen.findByLabelText('Environment policy'),{target:{value:'ngu'}})
  fireEvent.click(screen.getByText(/Apply Grid settings/))
  fireEvent.change(screen.getByLabelText('NGU beta'),{target:{value:'0.17'}})
  const expected=expect.objectContaining({policy:'ngu',episodes:200,max_steps:48,ngu_beta:.17})
  fireEvent.click(screen.getByText(/Download notebook/))
  await screen.findByText(/Export test/)
  expect(api.nguNotebook).toHaveBeenCalledWith(expected,'en')
  fireEvent.click(screen.getByText('Check connection'))
  await screen.findByText(/Connection ready/)
  expect(api.probeEnvironment).toHaveBeenCalledWith(expected)
  fireEvent.click(screen.getByText('Train agent'))
  await screen.findByText(/Training test/)
  expect(api.collectEnvironment).toHaveBeenCalledWith(expected)
})
