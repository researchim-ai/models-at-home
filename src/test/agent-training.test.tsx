import {afterEach,expect,it,vi} from 'vitest'
import {act,fireEvent,render,screen} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {api} from '@/api/client'
import type {PolicyRow,PolicySnapshot} from '@/api/policy-inspector'
import {VisualTasks} from '@/features/vlm/VisualTasks'
import {AgentLab} from '@/features/training/AgentLab'
import {preferencePair,trajectory} from '@/features/training/TrajectoryExport'
import {useTrainingStore} from '@/stores/trainingStore'
import i18n from '@/i18n'

afterEach(()=>vi.restoreAllMocks())

it('replays a command, undoes it and attaches a task mix only on request',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'listRuns').mockResolvedValue({runs:[]})
  vi.spyOn(api,'onlineScenarios').mockResolvedValue([
    {id:'warehouse', name:'Warehouse',turns:4,tools:['ACT'],preview:'Open locker'},
    {id:'calculator', name:'Calculator',turns:3,tools:['CALC'],preview:'Multiply'},
  ])
  vi.spyOn(api,'playEpisode').mockImplementation(async(_scenario,_seed,actions)=>({
    prompt:'Try ACT north',initial:'At dock',turns:4,tools:['ACT'],done:false,passed:false,
    steps:actions.map(action=>({action,ok:true,observation:'At locker'})),
  }))
  const prepare = vi.spyOn(api,'prepareScenarios').mockResolvedValue({
    train:'mixed.jsonl', validation:'test.jsonl', turns:4, preview:'mix', sizes:{count:256,validation:16},
  })
  const saved=useTrainingStore.getState()
  const cache=new QueryClient()
  try {
    saved.resetConfig()
    render(<QueryClientProvider client={cache}><AgentLab onNavigate={vi.fn()}/></QueryClientProvider>)
    const field = await screen.findByLabelText('Command or answer')
    fireEvent.change(field,{target:{value:'ACT north'}})
    fireEvent.click(screen.getByText('Send'))
    await screen.findByText('At locker')
    fireEvent.click(screen.getByText('Undo turn'))
    expect(screen.queryByText('At locker')).toBeNull()
    expect(prepare).not.toHaveBeenCalled()
    expect(useTrainingStore.getState().config.stage).toBe('pretrain')
    fireEvent.click(screen.getByText('Set up GRPO and LoRA'))
    fireEvent.click(screen.getByLabelText('Calculator'))
    expect(screen.getByLabelText(/Adjust task frequency/)).toBeChecked()
    fireEvent.click(screen.getByLabelText('Automatic rounds'))
    fireEvent.change(screen.getByLabelText('Steps per round'),{target:{value:'101'}})
    expect(screen.getByText('Create and attach tasks')).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Steps per round'),{target:{value:'25'}})
    expect(screen.getByLabelText(/Record dialogues/)).not.toBeChecked()
    fireEvent.click(screen.getByLabelText(/Record dialogues/))
    fireEvent.click(screen.getByText('Create and attach tasks'))
    await screen.findByText(/Attached. Continue/)
    expect(useTrainingStore.getState().config).toMatchObject({
      policy_turns:4,policy_round_steps:25,eval_steps:25,policy_curriculum:true,policy_record_observations:true,grpo_group_size:4,policy_patience:3,policy_save_best:true,
      grpo_dataset_path:'mixed.jsonl',val_data_path:'test.jsonl',policy_eval_limit:16,
    })
    act(()=>saved.updateConfig({dataset_path:'unrelated.jsonl'}))
    expect(useTrainingStore.getState().config.policy_round_steps).toBeUndefined()
  } finally {
    act(()=>useTrainingStore.setState(saved))
    cache.clear()
  }
})

it('exports complete recorded text only and pairs the first differing action under the same prefix',()=>{
  const group:PolicySnapshot['groups'][string]={prompt:'Task',index:0,size:2,rewards:[1,0],
    messages:[{role:'system',content:'Follow instructions'},{role:'user',content:'Task'}]}
  const call={key:'a',found:true,observation:'red',truncated:false}
  const good={group:'1',more_calls:false,text:'red',reward:1,calls:[call]} as PolicyRow
  const bad={...good,reward:0,text:'blue'}
  expect(trajectory(group,good)?.messages.map(m=>m.content)).toEqual([
    'Follow instructions','Task','LOOKUP a','Observation: red','red'])
  expect(preferencePair(group,good,bad)).toMatchObject({chosen:'red',rejected:'blue'})
  const other={...bad,calls:[{...call,key:'b',observation:'blue'}]}
  expect(preferencePair(group,good,other)).toEqual({
    prompt:'system: Follow instructions\nuser: Task',chosen:'LOOKUP a',rejected:'LOOKUP b'})
  expect(preferencePair(group,good,{...bad,group:'2'})).toBeNull()
  expect(preferencePair(group,good,{...bad,reward:1})).toBeNull()
  expect(trajectory({...group,vision:true},good)).toBeNull()
  expect(trajectory(group,{...good,more_calls:true})).toBeNull()
  expect(trajectory(group,{...good,calls:[{...call,truncated:true}]})).toBeNull()
  expect(trajectory(group,{...good,calls:[{...call,observation:undefined}]})).toBeNull()
})


it('creates the visual tasks on demand with the selected seed',async()=>{
  await i18n.changeLanguage('en')
  const data = {train:'visual/train.jsonl',validation:'visual/eval.jsonl',count:64,eval_count:8}
  const create = vi.spyOn(api,'visualTasks').mockResolvedValue(data)
  const attach = vi.fn()
  const cache = new QueryClient()
  render(<QueryClientProvider client={cache}><VisualTasks attach={attach}/></QueryClientProvider>)
  fireEvent.click(screen.getByText('Changing frames'))
  fireEvent.change(screen.getByLabelText('Seed'),{target:{value:'17'}})
  expect(create).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button',{name:/Create and attach/}))
  await screen.findByText(/visual\/train.jsonl/)
  expect(create).toHaveBeenCalledWith(17)
  expect(attach.mock.calls[0][0]).toEqual(data)
  cache.clear()
})
