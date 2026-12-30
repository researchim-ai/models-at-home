import {render,screen,fireEvent,waitFor} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {beforeEach,afterEach,it,expect,vi} from 'vitest'
import {AgentBenchmarks} from '@/components/benchmarking/AgentBenchmarks'
import {api} from '@/api/client'
import i18n from '@/i18n'
let client:QueryClient
beforeEach(async()=>{sessionStorage.clear();await i18n.changeLanguage('en');client=new QueryClient({defaultOptions:{queries:{retry:false}}});vi.spyOn(api,'labInventory').mockResolvedValue({experiments:[],models:[],datasets:[]});vi.spyOn(api,'agentBenchmarkCatalog').mockResolvedValue({endpoint_note:'Local endpoint',benchmarks:[{id:'arc_agi_3',name:'ARC-AGI-3',runtime:'arc',version:'0.9.10',source:'https://docs.arcprize.org/',note:'Official SDK and scorecard',ready:true,python:'/runtime/bin/python'},{id:'tau_bench_20',name:'tau-bench 2.0',runtime:'tau',version:'pinned',source:'https://github.com/sierra-research/tau2-bench',note:'Text manifest',ready:true,python:'/runtime/tau'}]});vi.spyOn(api,'labJob').mockResolvedValue({run_id:'lab_agent',config:{task:'agent_benchmark_setup'},metrics:{status:'completed'},running:false,result:null});vi.spyOn(api,'runLogs').mockResolvedValue({run_id:'lab_agent',stdout:'Official harness log',stderr:''});vi.spyOn(api,'agentBenchmarkPreflight').mockResolvedValue({ready:true,checks:[],note:'Ready',scope:'subset',estimate_note:'No invented ETA'});vi.spyOn(api,'agentBenchmarkStart').mockResolvedValue({run_id:'lab_agent'})})
afterEach(()=>{client.clear();vi.restoreAllMocks()})
function mount(){render(<QueryClientProvider client={client}><AgentBenchmarks initialBenchmark="arc_agi_3"/></QueryClientProvider>)}
it('discovers a served model and performs a fresh preflight before starting',async()=>{vi.spyOn(api,'agentBenchmarkModels').mockResolvedValue({models:['local-model']});mount();await screen.findByRole('button',{name:'ARC-AGI-3'});fireEvent.click(screen.getByRole('button',{name:'Find models'}));await screen.findByLabelText('Endpoint models');fireEvent.change(screen.getByLabelText('Endpoint models'),{target:{value:'local-model'}});fireEvent.click(screen.getByRole('button',{name:'Run agent benchmark'}));await waitFor(()=>expect(api.agentBenchmarkStart).toHaveBeenCalledWith(expect.objectContaining({benchmark:'arc_agi_3',policy_model:'local-model',limit:1,game_ids:['ls20']})));expect(api.agentBenchmarkPreflight).toHaveBeenCalledOnce();await screen.findByText(/Official harness log/)})
it('refuses launch when endpoint or runtime checks fail',async()=>{vi.spyOn(api,'agentBenchmarkPreflight').mockResolvedValue({ready:false,checks:[{name:'Model endpoint',ready:false,detail:'Offline'}],note:'Not ready',scope:'subset',estimate_note:'No ETA'});mount();await screen.findByRole('button',{name:'ARC-AGI-3'});fireEvent.change(screen.getByLabelText('Agent model'),{target:{value:'local-model'}});fireEvent.click(screen.getByRole('button',{name:'Run agent benchmark'}));await screen.findByText(/Resolve the preflight issues/);expect(api.agentBenchmarkStart).not.toHaveBeenCalled()})
it('provides separate user simulator and explicit text-language controls for tau',async()=>{mount();fireEvent.click(await screen.findByRole('button',{name:'tau-bench 2.0'}));expect(screen.getByLabelText('Simulated-user model')).toBeInTheDocument();expect(screen.getByLabelText('τ-bench language')).toHaveValue('all');expect(screen.queryByLabelText('ARC game IDs · comma separated')).not.toBeInTheDocument()})
it('installs an isolated official runtime without a model request',async()=>{vi.spyOn(api,'agentBenchmarkInstall').mockResolvedValue({run_id:'lab_agent'});mount();await screen.findByRole('button',{name:'ARC-AGI-3'});fireEvent.click(screen.getByRole('button',{name:'Install / repair runtime'}));await waitFor(()=>expect(api.agentBenchmarkInstall).toHaveBeenCalledWith('arc_agi_3'));expect(api.agentBenchmarkStart).not.toHaveBeenCalled()})

it('filters tasks, raises the selected Docker limits and keeps task IDs out of ARC',async()=>{
 const catalog=await api.agentBenchmarkCatalog()
 catalog.benchmarks.push({id:'terminal_bench_41',name:'Terminal-Bench',runtime:'harbor',version:'4.1.0',source:'',ready:true,note:'',python:'python',tasks:[
  {id:'terminal-bench/session-window-debug',cpus:2,memory_mb:4096,storage_mb:10240,gpus:0,gpu_types:[]},
  {id:'terminal-bench/math-eval-grader',cpus:8,memory_mb:16384,storage_mb:30720,gpus:1,gpu_types:['H100']},
 ]})
 mount()
 fireEvent.click(await screen.findByRole('button',{name:'Terminal-Bench'}))
 fireEvent.change(screen.getByLabelText('Agent model'),{target:{value:'local'}})
 const cpu=screen.getByLabelText('CPU only')
 fireEvent.click(cpu)
 expect(screen.queryByRole('checkbox',{name:/math-eval-grader/})).not.toBeInTheDocument()
 fireEvent.click(cpu)
 fireEvent.click(screen.getByRole('checkbox',{name:/math-eval-grader/}))
 fireEvent.click(screen.getByRole('button',{name:'Raise Docker limits'}))
 expect(screen.getByLabelText('CPU')).toHaveValue(8)
 expect(screen.getByLabelText('RAM · GiB')).toHaveValue(16)
 fireEvent.click(screen.getByRole('button',{name:'Set up a quick test'}))
 fireEvent.click(screen.getByRole('button',{name:'Check environment'}))
 await screen.findByText('No invented ETA')
 expect(api.agentBenchmarkPreflight).toHaveBeenLastCalledWith(expect.objectContaining({
   task_ids:['terminal-bench/session-window-debug'],max_steps:2,limit:1,policy_model:'local',cpus:2,memory_gib:4,
 }))
 fireEvent.click(screen.getByRole('button',{name:'ARC-AGI-3'}))
 expect(screen.queryByLabelText('CPU')).not.toBeInTheDocument()
 expect(screen.getByLabelText('Maximum agent steps')).toHaveValue(100)
 expect(screen.queryByText('No invented ETA')).not.toBeInTheDocument()
 const games=screen.getByLabelText('ARC game IDs · comma separated')
 fireEvent.change(games,{target:{value:'ls20,'}})
 expect(games).toHaveValue('ls20,')
 fireEvent.change(games,{target:{value:'ls20,ft09'}})
 fireEvent.click(screen.getByRole('button',{name:'Check environment'}))
 await screen.findByText('No invented ETA')
 expect(api.agentBenchmarkPreflight).toHaveBeenLastCalledWith(expect.objectContaining({task_ids:[],game_ids:['ls20','ft09']}))
})
