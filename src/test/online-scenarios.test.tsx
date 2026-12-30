import {afterEach,expect,it,vi} from 'vitest'
import {act,fireEvent,render,screen} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {api} from '@/api/client'
import {TransferResults} from '@/features/training/TransferResults'
import {OnlineEnvironment} from '@/features/llm/OnlineEnvironment'
import {useTrainingStore} from '@/stores/trainingStore'
import i18n from '@/i18n'

afterEach(()=>vi.restoreAllMocks())

it('attaches both splits, turns and the matching reward in the training store',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'onlineScenarios').mockResolvedValue([{id:'warehouse',name:'Warehouse',turns:4,tools:['ACT'],preview:'Open locker'}])
  const create=vi.spyOn(api,'prepareScenarios').mockResolvedValue({train:'train.jsonl',validation:'val.jsonl',turns:4,preview:'Open locker'})
  const saved=useTrainingStore.getState()
  const cache=new QueryClient()
  try {
    saved.updateConfig({stage:'grpo',grpo_algorithm:'grpo',mixed_precision:'bf16',parallel_mode:'single',grpo_reward_fn:'custom'})
    render(<QueryClientProvider client={cache}><OnlineEnvironment/></QueryClientProvider>)
    await screen.findByText('Open locker')
    fireEvent.click(screen.getByRole('button',{name:'Create and attach tasks'}))
    await screen.findByRole('status')
    expect(create).toHaveBeenCalledWith({scenario:'warehouse',count:128,validation:8,seed:42})
    expect(useTrainingStore.getState().config).toMatchObject({grpo_dataset_path:'train.jsonl',dataset_path:'train.jsonl',
      val_data_path:'val.jsonl',policy_turns:4,grpo_reward_fn:'exact_match'})
  }finally{
    act(()=>useTrainingStore.setState(saved))
    cache.clear()
  }
})

it('attaches the selected mix, enforces total limits and keeps rollout settings', async () => {
  await i18n.changeLanguage('en')
  vi.spyOn(api,'onlineScenarios').mockResolvedValue([
    {id:'warehouse', name:'Warehouse',turns:4,tools:['ACT'],preview:'Open locker'},
    {id:'calculator', name:'Calculator',turns:3,tools:['CALC'],preview:'Multiply'},
  ])
  const create = vi.spyOn(api,'prepareScenarios').mockResolvedValue({
    train:'mixed.jsonl', validation:'test.jsonl', turns:4, preview:'mix', sizes:{count:140,validation:12},
  })
  const saved = useTrainingStore.getState()
  const cache = new QueryClient()
  try {
    saved.updateConfig({stage:'grpo',grpo_algorithm:'grpo',mixed_precision:'bf16',parallel_mode:'single',
      tuning_method:'lora',training_backend:'models-at-home',gpu_ids:[0],policy_rollout_gpu:1,
      policy_rollout_engine:'transformers',policy_rollout_mode:'async'})
    render(<QueryClientProvider client={cache}><OnlineEnvironment/></QueryClientProvider>)
    fireEvent.click(await screen.findByRole('checkbox',{name:'Calculator'}))
    const button = screen.getByRole('button',{name:'Create and attach tasks'})
    fireEvent.change(screen.getByLabelText('Calculator · eval'),{target:{value:'512'}})
    expect(button).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Calculator · eval'),{target:{value:'4'}})
    fireEvent.change(screen.getByLabelText('Calculator · train'),{target:{value:'12'}})
    fireEvent.click(button)
    expect(await screen.findByRole('status')).toHaveTextContent('mixed.jsonl')
    expect(create).toHaveBeenCalledWith({seed:42,mix:[
      {scenario:'warehouse',count:128,validation:8}, {scenario:'calculator',count:12,validation:4},
    ]})
    expect(useTrainingStore.getState().config).toMatchObject({
      policy_turns:4,policy_eval_limit:12,policy_rollout_gpu:1,policy_rollout_mode:'async',val_data_path:'test.jsonl',
    })
  } finally {
    act(()=>useTrainingStore.setState(saved))
    cache.clear()
  }
})

it('attaches advanced tasks and a bounded transfer check, then clears it on a data change', async () => {
  await i18n.changeLanguage('en')
  vi.spyOn(api,'onlineScenarios').mockResolvedValue([
    {id:'warehouse', name:'Warehouse',turns:4,tools:['ACT'],preview:'Open locker'},
    {id:'dispatch', name:'Dispatch',turns:6,tools:['ACT','LOOKUP'],preview:'Find box',advanced:true},
  ])
  const create = vi.spyOn(api,'prepareScenarios').mockResolvedValue({
    train:'dispatch.jsonl', validation:'test.jsonl', turns:6, preview:'Find box',
  })
  const saved = useTrainingStore.getState()
  const cache = new QueryClient()
  try {
    saved.updateConfig({stage:'grpo',grpo_algorithm:'grpo',mixed_precision:'bf16',parallel_mode:'single',
      grpo_max_new_tokens:64,policy_transfer_count:undefined})
    render(<QueryClientProvider client={cache}><OnlineEnvironment lab/></QueryClientProvider>)
    fireEvent.click(await screen.findByRole('button',{name:'Advanced'}))
    expect(screen.getByLabelText('Dispatch')).toBeChecked()
    expect(screen.getByLabelText('Warehouse')).not.toBeChecked()
    fireEvent.click(screen.getByLabelText(/Test skill transfer/))
    const button = screen.getByRole('button',{name:'Create and attach tasks'})
    const count = screen.getByLabelText('Cases per family')
    fireEvent.change(count,{target:{value:'25'}})
    expect(button).toBeDisabled()
    fireEvent.change(count,{target:{value:'3'}})
    expect(screen.getByText('Extra dialogues · 18')).toBeInTheDocument()
    fireEvent.click(button)
    expect(await screen.findByRole('status')).toHaveTextContent('dispatch.jsonl')
    expect(create).toHaveBeenCalledWith({scenario:'dispatch',count:128,validation:8,seed:42})
    expect(useTrainingStore.getState().config).toMatchObject({
      policy_turns:6,policy_transfer_count:3,grpo_max_new_tokens:160,
    })
    act(()=>saved.updateConfig({dataset_path:'other.jsonl'}))
    expect(useTrainingStore.getState().config.policy_transfer_count).toBeUndefined()
    expect(screen.getByLabelText(/Test skill transfer/)).not.toBeChecked()
  } finally {
    act(()=>useTrainingStore.setState(saved))
    cache.clear()
  }
})

it('shows gained and lost cases even if total transfer accuracy stays unchanged',async()=>{
  await i18n.changeLanguage('en')
  const good = {tokens:9,tools:['LOOKUP+','ACT+'],eligible:true,answered:true,passed:true}
  const bad = {...good,tools:['ACT-'],eligible:false,passed:false}
  render(<TransferResults report={{version:'test',step:4,pairs:[
    {task:'access',before:good,after:bad}, {task:'access',before:bad,after:good},
  ]}}/>)
  expect(screen.getByText('Newly solved 1 · Regressions 1')).toBeInTheDocument()
  fireEvent.click(screen.getByText('Gate access · before 1/2 · after 1/2'))
  expect(screen.getByText('Required actions missing')).toBeInTheDocument()
  expect(screen.getByText(/Check the order of tool calls/)).toBeInTheDocument()
  expect(screen.getAllByText(/Required actions missing · 9 tokens/)).toHaveLength(2)
})

it('switches to SFT with the dialogue file only on explicit request',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'onlineScenarios').mockResolvedValue([
    {id:'warehouse', name:'Warehouse',turns:4,tools:['ACT'],preview:'Open locker'},
  ])
  const create = vi.spyOn(api,'prepareScenarios').mockResolvedValue({
    train:'warehouse.jsonl',validation:'val.jsonl',turns:4,preview:'Open locker',demonstrations:'demos.jsonl',
  })
  const saved = useTrainingStore.getState()
  const cache = new QueryClient()
  const launch = vi.fn()
  try {
    saved.updateConfig({stage:'grpo',training_backend:'models-at-home',grpo_algorithm:'grpo',
      mixed_precision:'bf16',parallel_mode:'single',policy_transfer_count:undefined})
    render(<QueryClientProvider client={cache}><OnlineEnvironment lab onSft={launch}/></QueryClientProvider>)
    await screen.findByText('Open locker')
    fireEvent.click(screen.getByLabelText(/Create a separate SFT/))
    fireEvent.click(screen.getByRole('button',{name:'Create and attach tasks'}))
    const button = await screen.findByRole('button',{name:'Configure SFT'})
    expect(create).toHaveBeenCalledWith(expect.objectContaining({demonstrations:true}))
    expect(useTrainingStore.getState().config.stage).toBe('grpo')
    fireEvent.click(button)
    expect(launch).toHaveBeenCalledOnce()
    expect(useTrainingStore.getState().config).toMatchObject({
      stage:'sft',dataset_path:'demos.jsonl',sft_data_format:'chat',sft_train_on_completions_only:true,
      val_data_path:undefined,grpo_dataset_path:undefined,merge_lora:true,
    })
  } finally {
    act(()=>useTrainingStore.setState(saved))
    cache.clear()
  }
})
