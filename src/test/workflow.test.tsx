import {WorkflowLibrary} from '@/features/llm/WorkflowLibrary'
import {initialActionWorkflow} from '@/features/vla/ActionPipeline'
import {BenchmarkFields} from '@/features/llm/WorkflowBenchmarks'
import type {Benchmark} from '@/api/endpoints/workflows'
import {useState} from 'react'
import {afterEach,expect,it,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,waitFor} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {api} from '@/api/client'
import {initialVisionWorkflow,initialWorkflow,WorkflowBuilder} from '@/features/llm/WorkflowBuilder'
import i18n from '@/i18n'

afterEach(()=>{cleanup();vi.restoreAllMocks()})

it.each([initialWorkflow,initialVisionWorkflow])('rechecks $modality workflows on engine or stage changes',async initial=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'gpuInfo').mockResolvedValue({gpus:[]})
  vi.spyOn(api,'listModels').mockResolvedValue({models:[]})
  vi.spyOn(api,'listTrainedModels').mockResolvedValue({models:[]})
  vi.spyOn(api,'listDatasets').mockResolvedValue({datasets:[]})
  vi.spyOn(api,'workflowRuns').mockResolvedValue([])
  vi.spyOn(api,'trainingRewards').mockResolvedValue([])
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([])
  vi.spyOn(api,'workflowPlan').mockImplementation(async req=>({
    id:'review-'+req.sft_steps, data:{image:req.modality==='vlm'?'data:image/png;base64,abc':undefined,rows:64,train:56,removed:0,test:8,prompt:'Question',answer:'4'},
    stages:['data','grpo','evaluate'], gpu:{id:0,name:'GPU test',free:20}, memory:4,disk:2,method:'lora',
  }))
  const start=vi.spyOn(api,'workflowStart').mockResolvedValue({id:'job'})
  const select=vi.fn()
  function Harness(){
    const [draft,edit]=useState({...initial,model_path:'model'})
    return <WorkflowBuilder {...{draft,edit,select}} selected="" monitor={vi.fn()}/>
  }
  render(<QueryClientProvider client={new QueryClient()}><Harness/></QueryClientProvider>)
  const button=screen.getByRole('button',{name:'Run pipeline'})
  expect(button).toBeDisabled()
  await screen.findByText('GPU test')
  fireEvent.change(screen.getByLabelText('Training backend'),{target:{value:'unsloth'}})
  expect(button).toBeDisabled()
  await screen.findByText('GPU test')
  if(initial.modality==='vlm'){
    expect(screen.getByAltText('Training example')).toBeInTheDocument()
    expect(screen.queryByText(/Generate multiplication/)).toBeNull()
    expect(api.trainingRewards).toHaveBeenCalledWith('vlm')
  }else expect(screen.getByText(/whole conversation/)).toBeInTheDocument()
  fireEvent.click(screen.getByLabelText(/SFT · Reference answers/))
  expect(button).toBeDisabled()
  await screen.findByText('GPU test')
  fireEvent.click(button)
  await waitFor(()=>expect(select).toHaveBeenCalledWith('job'))
  expect(start.mock.calls[0][0]).toMatchObject({id:'review-0',sft_steps:0,policy_steps:5,modality:initial.modality,backend:'unsloth'})
})



it('separates regressions from fixes and flags uniform reward groups',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'workflowRuns').mockResolvedValue([])
  const row=(image:string,before:boolean)=>({
    image,prompt:'How many?',answer:'2',thumbnail:'data:image/png;base64,abc',
    predictions:{base:{answer:before?'2':'3',correct:before},grpo:{answer:before?'1':'2',correct:!before}},
  })
  vi.spyOn(api,'workflowRun').mockResolvedValue({
    id:'v',modality:'vlm',model:'test',request:{...initialVisionWorkflow,sft_steps:0},created:'2026-01-01',stage:'evaluate',status:'completed',running:false,
    summary:{id:'plan',stages:['data','grpo','evaluate'],data:{rows:4,train:2,test:2,prompt:'',answer:'',removed:0},gpu:{id:0,name:'GPU',free:20},memory:4,disk:2,method:'lora'},
    metrics:{completed:{grpo:{groups:2,uniform:2,max_grad_norm:0}}},
    comparison:{scores:{grpo:.5,base:.5},rows:[row('one',true),row('two',false)]},
  })
  render(<QueryClientProvider client={new QueryClient()}><WorkflowBuilder draft={initialVisionWorkflow} edit={vi.fn()} select={vi.fn()} selected="v"/></QueryClientProvider>)
  await screen.findByText(/gradients were zero/)
  expect(screen.getAllByAltText('Test example')).toHaveLength(2)
  fireEvent.click(screen.getByRole('button',{name:'New errors · 1'}))
  expect(document.querySelector('.wf-report .wf-answer:last-child span')?.textContent).toBe('1')
  expect(screen.getAllByAltText('Test example')).toHaveLength(1)
  fireEvent.click(screen.getByRole('button',{name:'Fixed · 1'}))
  expect(document.querySelector('.wf-report .wf-answer span')?.textContent).toBe('3')
})

it('opens only templates for the current modality and lets the user undo the change',async()=>{
  await i18n.changeLanguage('en')
  const apply=vi.fn()
  const next={...initialActionWorkflow,seed:123,demonstrations:16}
  vi.spyOn(api,'workflowTemplates').mockResolvedValue([
    {id:'one',created:'',request:next,name:'Pick up'},
    {id:'two',created:'',request:initialWorkflow,name:'Text template'},
  ])
  render(<QueryClientProvider client={new QueryClient()}><WorkflowLibrary draft={initialActionWorkflow} apply={apply}/></QueryClientProvider>)
  fireEvent.click(screen.getByRole('button',{name:'Pipeline library'}))
  expect(await screen.findByText('Pick up')).toBeInTheDocument()
  expect(screen.queryByText('Text template')).toBeNull()
  fireEvent.click(screen.getByRole('button',{name:'Open'}))
  expect(apply).toHaveBeenLastCalledWith(next)
  fireEvent.click(screen.getByRole('button',{name:'Undo'}))
  expect(apply).toHaveBeenLastCalledWith(initialActionWorkflow)
})

it('allows changing the default benchmark and limits a workflow to five tasks',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'workflowTasks').mockResolvedValue(['arc_easy','a','b','c','d','e','f'].map(id=>({id,name:id,metric:'acc'})))
  function Form(){
    const [value,change]=useState<Benchmark|null>(null)
    return <BenchmarkFields value={value} change={change}/>
  }
  render(<QueryClientProvider client={new QueryClient()}><Form/></QueryClientProvider>)
  fireEvent.click(screen.getByLabelText('Benchmark after training'))
  fireEvent.click(await screen.findByLabelText('arc_easy'))
  expect(screen.getByRole('alert')).toHaveTextContent('Select at least one task')
  for(const name of ['a','b','c','d','e'])fireEvent.click(screen.getByLabelText(name))
  expect(screen.getByLabelText('f')).toBeDisabled()
  expect(screen.queryByRole('alert')).toBeNull()
  fireEvent.click(screen.getByLabelText('Benchmark after training'))
  expect(screen.queryByLabelText('Samples per task')).toBeNull()
})
