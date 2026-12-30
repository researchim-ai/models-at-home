import {render,screen,fireEvent,waitFor} from '@testing-library/react'
import {MemoryRouter} from 'react-router-dom'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {beforeEach,afterEach,expect,it,vi} from 'vitest'
import {Benchmarking} from '@/pages/Benchmarking'
import {api} from '@/api/client'
import i18n from '@/i18n'
import type {BenchmarkCatalog,BenchmarkPreflight,BenchmarkHistory} from '@/api/benchmark-types'
const catalog:BenchmarkCatalog={required_version:'0.4.13',requirement:'lm_eval[hf,ifeval]==0.4.13',runtime:{ready:true,python:'/venv/python',harness_version:'0.4.13',detail:'Ready',cuda_available:true},tasks:[{id:'arc_easy',name:'ARC Easy',category:'reasoning',fewshot:0,primary_metric:'acc_norm,none',description_ru:'Наука',description_en:'Science questions.',source:'https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/arc',grouped:false,generation:false},{id:'mmlu',name:'MMLU',category:'knowledge',fewshot:5,primary_metric:'acc,none',description_ru:'Знания',description_en:'57 academic subjects.',source:'https://github.com/EleutherAI/lm-evaluation-harness',grouped:true,generation:false}],presets:[{id:'quick',name_ru:'Быстро',name_en:'Quick check',tasks:['arc_easy']}]}
const preflight:BenchmarkPreflight={ready:true,runtime:catalog.runtime,memory:{estimated_memory_gib:3,free_memory_gib:20,appears_to_fit:true,weight_bytes:100,architecture:'gpt2',note:'Estimate'},context_ok:true,native_context:4096,scope:'subset',limit_per_leaf_task:25,downloads:'HF cache'}
let query:QueryClient
beforeEach(async()=>{sessionStorage.clear();await i18n.changeLanguage('en');query=new QueryClient({defaultOptions:{queries:{retry:false}}});vi.spyOn(api,'labInventory').mockResolvedValue({experiments:[],datasets:[],models:[{id:'model1',name:'Tiny model',path:'/models/tiny',size_bytes:100,type:'local',format:'hf',owned:true,can_trash:true,run_ids:[],config:{model_type:'gpt2'},adapter:{}}]});vi.spyOn(api,'benchmarkCatalog').mockResolvedValue(catalog);vi.spyOn(api,'benchmarkHistory').mockResolvedValue({runs:[]});vi.spyOn(api,'benchmarkPreflight').mockResolvedValue(preflight);vi.spyOn(api,'benchmarkStart').mockResolvedValue({run_id:'lab_benchmark'});vi.spyOn(api,'labJob').mockResolvedValue({run_id:'lab_benchmark',config:{task:'benchmarking',name:'Run',model_path:'/models/tiny'},running:false,metrics:{status:'completed'},result:null})})
afterEach(()=>{query.clear();vi.restoreAllMocks()})
function mount(){return render(<QueryClientProvider client={query}><MemoryRouter><Benchmarking/></MemoryRouter></QueryClientProvider>)}
async function prepare(){mount();await screen.findByText('Tiny model');fireEvent.change(screen.getByLabelText('Local model'),{target:{value:'/models/tiny'}});fireEvent.click(screen.getByRole('button',{name:'Quick check'}));fireEvent.click(screen.getByRole('button',{name:'Check readiness'}));await screen.findByText('Preliminary checks passed')}
it('runs only after readiness and preserves an explicit subset protocol',async()=>{await prepare();fireEvent.click(screen.getByRole('button',{name:'Run benchmarks'}));await waitFor(()=>expect(api.benchmarkStart).toHaveBeenCalledWith(expect.objectContaining({model_path:'/models/tiny',tasks:['arc_easy'],limit:25,num_fewshot:null,apply_chat_template:false})));await screen.findByRole('tab',{name:'Results',selected:true})})
it('invalidates preflight when context or selected tasks change',async()=>{await prepare();expect(screen.getByRole('button',{name:'Run benchmarks'})).toBeEnabled();fireEvent.click(screen.getByLabelText('Benchmark MMLU'));expect(screen.getByRole('button',{name:'Run benchmarks'})).toBeDisabled();expect(api.benchmarkStart).not.toHaveBeenCalled()})
it('uses null limit for full benchmark runs and makes grouped tasks clear',async()=>{await prepare();fireEvent.change(screen.getByLabelText('Scope'),{target:{value:'full'}});expect(screen.queryByLabelText('Examples per leaf task')).not.toBeInTheDocument();fireEvent.click(screen.getByRole('button',{name:'Check readiness'}));await waitFor(()=>expect(api.benchmarkPreflight).toHaveBeenLastCalledWith(expect.objectContaining({limit:null})));expect(screen.getByText('Task group')).toBeInTheDocument()})
it('queues the validated benchmark with its resource budget',async()=>{vi.spyOn(api,'labEnqueue').mockResolvedValue({id:'q1'});await prepare();fireEvent.click(screen.getByRole('button',{name:'Add to queue'}));await waitFor(()=>expect(api.labEnqueue).toHaveBeenCalledWith(expect.objectContaining({kind:'benchmarking',resource:'cuda',memory_gib:3,payload:expect.objectContaining({tasks:['arc_easy']})})))})
it('offers installation when the pinned runner is missing',async()=>{vi.spyOn(api,'benchmarkCatalog').mockResolvedValue({...catalog,runtime:{...catalog.runtime,ready:false,harness_version:null,detail:'missing'}});vi.spyOn(api,'benchmarkInstall').mockResolvedValue({run_id:'lab_setup'});mount();await screen.findByRole('button',{name:'Install runner'});expect(screen.getByRole('button',{name:'Check readiness'})).toBeDisabled();fireEvent.click(screen.getByRole('button',{name:'Install runner'}));await waitFor(()=>expect(api.benchmarkInstall).toHaveBeenCalledOnce())})
it('warns when compared runs use different protocols and shows actual scores',async()=>{const base={name:'Test',created_at:1,status:'completed',running:false,protocol:{tasks:['arc_easy']},partial_run:true,result_status:'completed',rows:[{benchmark:'arc_easy',task:'arc_easy',metric:'acc_norm,none',value:.5,stderr:.1,samples:2,group:false,higher_is_better:true}]};const history:BenchmarkHistory={runs:[{...base,id:'run1',model_path:'/models/a',protocol_sha256:'one'},{...base,id:'run2',model_path:'/models/b',protocol_sha256:'two'}]};vi.spyOn(api,'benchmarkHistory').mockResolvedValue(history);mount();fireEvent.click(screen.getByRole('tab',{name:'History & comparison'}));await screen.findByLabelText('Compare run1');fireEvent.click(screen.getByLabelText('Compare run1'));fireEvent.click(screen.getByLabelText('Compare run2'));await screen.findByText(/Direct ranking would be misleading/);expect(screen.getAllByText('50.00%')).toHaveLength(2)})
it('shows modern benchmarks first and exposes reference tests on demand',async()=>{vi.spyOn(api,'benchmarkCatalog').mockResolvedValue({...catalog,tasks:[{...catalog.tasks[0],era:'reference'},{...catalog.tasks[1],id:'mah_aime26',name:'AIME 2026',era:'modern',generation:true,recommended_generation_tokens:32768}]});mount();await screen.findByLabelText('Benchmark AIME 2026');expect(screen.queryByLabelText('Benchmark ARC Easy')).not.toBeInTheDocument();fireEvent.click(screen.getByRole('button',{name:'All benchmarks'}));await screen.findByLabelText('Benchmark ARC Easy')})
it('makes decoding, output budget and overflow policy explicit in readiness',async()=>{await prepare();fireEvent.change(screen.getByLabelText('Generation protocol'),{target:{value:'task'}});fireEvent.change(screen.getByLabelText('Decoding'),{target:{value:'sample'}});fireEvent.change(screen.getByLabelText('Context overflow'),{target:{value:'allow_truncation'}});fireEvent.click(screen.getByRole('button',{name:'Check readiness'}));await waitFor(()=>expect(api.benchmarkPreflight).toHaveBeenLastCalledWith(expect.objectContaining({generation_policy:'task',sampling:'sample',temperature:.6,overflow_policy:'allow_truncation'})))})
it('keeps a protocol violation visible and prevents starting the run',async()=>{vi.spyOn(api,'benchmarkPreflight').mockResolvedValue({...preflight,ready:false,protocol_issues:['AIME: budget leaves no prompt room']});mount();await screen.findByText('Tiny model');fireEvent.change(screen.getByLabelText('Local model'),{target:{value:'/models/tiny'}});fireEvent.click(screen.getByRole('button',{name:'Check readiness'}));await screen.findByText('AIME: budget leaves no prompt room');expect(screen.getByRole('button',{name:'Run benchmarks'})).toBeDisabled();expect(api.benchmarkStart).not.toHaveBeenCalled()})

it('selects a hub model and downloads then benchmarks with one action and a fresh readiness check',async()=>{
 vi.spyOn(api,'benchmarkCatalog').mockResolvedValue({...catalog,model_presets:[{repo_id:'Qwen/Qwen3-0.6B',name:'Qwen3 tiny',parameters_b:.6,family:'reasoning',think_end_token:'</think>'}]})
 mount();await screen.findByText('Tiny model')
 fireEvent.change(screen.getByLabelText('Model source'),{target:{value:'hub'}})
 fireEvent.click(await screen.findByRole('button',{name:/Qwen3 tiny/}))
 fireEvent.click(screen.getByRole('button',{name:'Quick check'}))
 fireEvent.click(screen.getByRole('button',{name:'Download & benchmark'}))
 await waitFor(()=>expect(api.benchmarkStart).toHaveBeenCalledWith(expect.objectContaining({model_path:'',model_repo_id:'Qwen/Qwen3-0.6B',model_revision:'main',apply_chat_template:true,think_end_token:'</think>',tasks:['arc_easy']})))
 expect(api.benchmarkPreflight).toHaveBeenCalledOnce()
 await screen.findByRole('tab',{name:'Results',selected:true})
})

it('filters categories across the full catalog and adds the visible category',async()=>{
 vi.spyOn(api,'benchmarkCatalog').mockResolvedValue({...catalog,tasks:[{...catalog.tasks[0],era:'reference'},{...catalog.tasks[1],era:'modern'}],categories:[{id:'reasoning',name_ru:'Логика',name_en:'Reasoning',count:1},{id:'knowledge',name_ru:'Знания',name_en:'Knowledge',count:1}]})
 mount();await screen.findByLabelText('Benchmark MMLU')
 fireEvent.click(screen.getByRole('button',{name:'All benchmarks'}))
 fireEvent.click(screen.getByRole('button',{name:/Reasoning/}))
 expect(screen.getByLabelText('Benchmark ARC Easy')).toBeInTheDocument()
 expect(screen.queryByLabelText('Benchmark MMLU')).not.toBeInTheDocument()
 fireEvent.click(screen.getByRole('button',{name:'Add all visible'}))
 expect(screen.getByLabelText('Benchmark ARC Easy')).toBeChecked()
})

it('keeps external frontier evaluations separate from selectable public benchmark tasks',async()=>{
 vi.spyOn(api,'benchmarkCatalog').mockResolvedValue({...catalog,landscape_checked_at:'2026-11-27',landscape:[{name:'Terminal-Bench 4.1',kind:'agent',source:'https://www.tbench.ai/',detail_ru:'Нужен агент',detail_en:'An agent harness is required; not connected to this runner.'}]})
 mount();await screen.findByText('Tiny model')
 fireEvent.click(screen.getByRole('tab',{name:'Frontier evaluations'}))
 await screen.findByText('Terminal-Bench 4.1')
 expect(screen.getByText('Agent harness required')).toBeInTheDocument()
 expect(screen.queryByLabelText('Benchmark Terminal-Bench 4.1')).not.toBeInTheDocument()
 expect(screen.getByRole('link',{name:/Official source/})).toHaveAttribute('href','https://www.tbench.ai/')
})

it('removes gated benchmarks only on request and rechecks the remaining set', async()=>{
  await prepare()
  fireEvent.click(screen.getByLabelText('Benchmark MMLU'))
  vi.mocked(api.benchmarkPreflight).mockResolvedValueOnce({...preflight, ready:false,
    restricted_tasks:['mmlu'], protocol_issues:['Access denied']})
  fireEvent.click(screen.getByRole('button',{name:'Check readiness'}))
  fireEvent.click(await screen.findByRole('button',{name:/Remove tasks without access/}))
  expect(screen.getByLabelText('Benchmark MMLU')).not.toBeChecked()
  expect(screen.getByLabelText('Benchmark ARC Easy')).toBeChecked()
  expect(screen.getByRole('button',{name:'Run benchmarks'})).toBeDisabled()
  fireEvent.click(screen.getByRole('button',{name:'Check readiness'}))
  await screen.findByText('Preliminary checks passed')
  expect(api.benchmarkPreflight).toHaveBeenLastCalledWith(expect.objectContaining({tasks:['arc_easy']}))
})
