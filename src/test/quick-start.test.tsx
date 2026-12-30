import { useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { api } from '@/api/client'
import { ApiError } from '@/api/transport'
import type { QuickPlan } from '@/api/endpoints/training'
import { GRPOSamplesCard } from '@/features/llm/GRPOSamplesCard'
import { QuickStart, type QuickDraft } from '@/features/llm/QuickStart'
import { useTrainingStore } from '@/stores/trainingStore'
import i18n from '@/i18n'

const initial = useTrainingStore.getState()
const navigate = vi.fn()
const research = vi.fn()
const plan:QuickPlan = {
  issue:null,id:'plan', config:{stage:'sft',seq_len:512,model_path:'qwen',tuning_method:'lora'},
  data:{prompt:'2+2',answer:'4',longest:4,count:32},gpu:{id:0,name:'GPU test',total:24,free:20},
  memory:[2,5],lora_memory:[2,5],adapter_mib:4,adapter_max_mib:500,disk:2,disk_free:100,seconds:null,params:10000,
}

function Harness() {
  const [draft,setDraft] = useState<QuickDraft>({recipe:'chat',steps:20,model:'qwen',gpu:null,paths:{}})
  return <QuickStart {...{draft,setDraft,navigate,research}}/>
}

afterEach(()=>{
  cleanup()
  vi.restoreAllMocks()
  useTrainingStore.setState(initial)
  navigate.mockClear()
  research.mockClear()
})

async function setup() {
  await i18n.changeLanguage('en')
  vi.spyOn(api,'gpuInfo').mockResolvedValue({gpus:[]})
  vi.spyOn(api,'listModels').mockResolvedValue({models:[]})
  vi.spyOn(api,'listTrainedModels').mockResolvedValue({models:[]})
  vi.spyOn(api,'listDatasets').mockResolvedValue({datasets:[]})
  vi.spyOn(api,'quickExample').mockResolvedValue({path:'demo.jsonl'})
  vi.spyOn(api,'quickPlan').mockResolvedValue(plan)
  vi.spyOn(api,'getRun').mockImplementation(()=>new Promise(()=>{}))
  const start = vi.spyOn(api,'quickStart').mockResolvedValue({run_id:'ready'})
  render(<QueryClientProvider client={new QueryClient()}><Harness/></QueryClientProvider>)
  expect(screen.getByText(/Start training/)).toBeDisabled()
  fireEvent.click(screen.getByText('Create 64 examples'))
  await screen.findByText('2+2')
  return start
}

it('keeps recipe drafts separate and sends only the reviewed request to monitoring',async()=>{
  const start = await setup()
  fireEvent.click(screen.getByText('Exact answers'))
  expect(screen.getByText(/Start training/)).toBeDisabled()
  expect(screen.queryByText('2+2')).toBeNull()
  fireEvent.click(screen.getByText('Chat'))
  await screen.findByText('2+2')
  fireEvent.click(screen.getByText(/Start training/))
  await waitFor(()=>expect(navigate).toHaveBeenCalledWith('monitoring'))
  expect(start.mock.calls[0][0]).toEqual({id:'plan',recipe:'chat',steps:20,model_path:'qwen',gpu:null,dataset_path:'demo.jsonl'})
  expect(useTrainingStore.getState().activeRunId).toBe('ready')
  expect(useTrainingStore.getState().config).toEqual(initial.config)
})

it('blocks a stale plan until reviewed again and supports explicit handoff',async()=>{
  const start = await setup()
  start.mockRejectedValueOnce(new ApiError(409,'changed'))
  fireEvent.click(screen.getByText(/Start training/))
  expect(await screen.findByRole('alert')).toHaveTextContent('plan has changed')
  expect(screen.getByText(/Start training/)).toBeDisabled()
  fireEvent.click(screen.getByText('Recheck'))
  await screen.findByText('2+2')
  await waitFor(()=>expect(screen.getByText(/Start training/)).toBeEnabled())
  fireEvent.click(screen.getByText('Open in Research'))
  expect(research).toHaveBeenCalledOnce()
  expect(useTrainingStore.getState().config).toMatchObject(plan.config)
})

it('displays the reference and individual rewards from a native group alongside older records',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'grpoSamples').mockResolvedValue({samples:[
    {engine:'homellm_text_native_v1',step:0,prompt:'Pick one',completions:['A','B','B','D'],rewards:[1,0,0,0],reference_answer:'A'},
    {step:2,prompt:'Old format',completion:'Legacy answer',reward:0.5},
  ]})
  render(<QueryClientProvider client={new QueryClient()}><GRPOSamplesCard runId="sample" finished/></QueryClientProvider>)
  fireEvent.click(await screen.findByText('Step 1'))
  expect(screen.getByText('Mean reward 0.250')).toBeVisible()
  expect(screen.getByText('Reference')).toBeVisible()
  expect(screen.getAllByText('Reward 0.000')).toHaveLength(3)
  expect(screen.getByText('Reward 1.000')).toBeVisible()
  fireEvent.click(screen.getByText('Step 2'))
  expect(screen.getByText('Legacy answer')).toBeVisible()
})
