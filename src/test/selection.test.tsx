import {useState} from 'react'
import {fireEvent,render,screen,waitFor} from '@testing-library/react'
import {it,expect,vi,afterEach} from 'vitest'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import i18n from '@/i18n'
import {api} from '@/api/client'
import type {SelectionConfig} from '@/api/endpoints/selection'
import {SelectionTab} from '@/features/llm/SelectionTab'
import {SelectionResults} from '@/features/llm/SelectionResults'
import {useTrainingStore} from '@/stores/trainingStore'

afterEach(()=>{vi.restoreAllMocks();useTrainingStore.getState().resetConfig()})

it('invalidates checked settings, previews answers and sends only selected rows to chat SFT',async()=>{
  await i18n.changeLanguage('en')
  const lesson={formula:'argmax',use:'Rank',experiment:'Compare',diagnostic:'Verify'}
  vi.spyOn(api,'selectionMethods').mockResolvedValue([{id:'best_of_n',label:'Best-of-N',paper:'2406.00832',en:lesson,ru:lesson}])
  vi.spyOn(api,'trainingRewards').mockResolvedValue([])
  vi.spyOn(api,'selectionJobs').mockResolvedValue([])
  vi.spyOn(api,'checkSelection').mockResolvedValue({rows:2})
  vi.spyOn(api,'startSelection').mockResolvedValue({id:'job'})
  vi.spyOn(api,'selectionJob').mockResolvedValue({method:'best_of_n',model:'',status:'completed',total:2,round:1,
    dataset:'/data/selected.jsonl',trace:'/data/trace.jsonl',history:[{round:1,accepted:1,covered:1,candidates:3,hinted:0}],
    rows:[{prompt:'Question',reference:'a',candidates:[{answer:'a',reason:'',hinted:false,total:1,parts:[]}]}]})
  const launch=vi.fn()
  function Page(){
    const [draft,setDraft]=useState<Partial<SelectionConfig>>({dataset:'/data/tasks.jsonl'})
    return <SelectionTab draft={draft} setDraft={setDraft} launch={launch}/>
  }
  const client=new QueryClient()
  const view=render(<QueryClientProvider client={client}><Page/></QueryClientProvider>)
  await screen.findByText('Best-of-N')
  const start=screen.getByRole('button',{name:'Start selection'})
  const check=screen.getByRole('button',{name:'Check data'})
  expect(start).toBeDisabled()
  fireEvent.click(check)
  await waitFor(()=>expect(start).toBeEnabled())
  fireEvent.change(screen.getByLabelText('Minimum reward'),{target:{value:'0.3'}})
  expect(start).toBeDisabled()
  fireEvent.click(check)
  await waitFor(()=>expect(start).toBeEnabled())
  fireEvent.click(start)
  await screen.findByText('Question')
  expect(api.startSelection).toHaveBeenCalledWith(expect.objectContaining({threshold:.3,source:'file'}))
  fireEvent.click(screen.getByRole('button',{name:'Use in SFT'}))
  expect(launch).toHaveBeenCalledOnce()
  expect(useTrainingStore.getState().config).toMatchObject({stage:'sft',sft_data_format:'chat',dataset_path:'/data/selected.jsonl'})
  view.unmount()
  client.clear()
})

it('prevents SFT on an empty round but lets users return to earlier successful rounds',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'selectionJob').mockImplementation(async(_id,_offset,round)=>({
    method:'star',model:'/base',status:'completed',round:2,total:1,rows:[],
    history:[{round:1,accepted:1,covered:1,candidates:2,hinted:0},{round:2,accepted:0,covered:0,candidates:4,hinted:0}],
    dataset:round===1?'/round-1/selected.jsonl':undefined,
  }))
  const client=new QueryClient()
  const view=render(<QueryClientProvider client={client}><SelectionResults id="x" launch={vi.fn()}/></QueryClientProvider>)
  await screen.findByText(/No examples passed/)
  expect(screen.queryByText('Use in SFT')).toBeNull()
  fireEvent.click(screen.getByText(/Round 1/))
  fireEvent.click(await screen.findByText('Use in SFT'))
  expect(useTrainingStore.getState().config).toMatchObject({dataset_path:'/round-1/selected.jsonl',base_model_path:'/base'})
  view.unmount()
  client.clear()
})
