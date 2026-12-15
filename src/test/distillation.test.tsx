import {useState} from 'react'
import {fireEvent,render,screen,waitFor} from '@testing-library/react'
import {it,expect,vi,afterEach} from 'vitest'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import i18n from '@/i18n'
import {api} from '@/api/client'
import {DistillationTab, type Draft} from '@/features/llm/DistillationTab'
import {useTrainingStore} from '@/stores/trainingStore'

afterEach(()=>{vi.restoreAllMocks();useTrainingStore.getState().setActiveRunId(null)})

it('checks the exact MiniLLM settings before export or training',async()=>{
  await i18n.changeLanguage('en')
  const lesson={formula:'KL',use:'Teacher mixing',experiment:'Compare',diagnostic:'Check'}
  vi.spyOn(api,'distillationMethods').mockResolvedValue([{id:'minillm',label:'MiniLLM',paper:'2306.08543',en:lesson,ru:lesson}])
  vi.spyOn(api,'checkDistillation').mockResolvedValue({device:'CPU',rows:3,vocab:100,base_gib:1,free_gib:8})
  vi.spyOn(api,'startDistillation').mockResolvedValue({run_id:'kd_test'})
  vi.spyOn(api,'getRun').mockRejectedValue(new Error('Pending'))
  vi.spyOn(api,'pipelineNotebook').mockRejectedValue(new Error('Export unavailable'))
  const monitor=vi.fn()
  function Page(){
    const [draft,setDraft]=useState<Draft>({student:'/student',teacher:'/teacher',dataset:'/data',device:'cpu'})
    return <DistillationTab draft={draft} setDraft={setDraft} monitor={monitor}/>
  }
  const client=new QueryClient({defaultOptions:{queries:{retry:false}}})
  const view=render(<QueryClientProvider client={client}><Page/></QueryClientProvider>)
  fireEvent.click(await screen.findByRole('button',{name:'MiniLLM'}))
  expect(screen.queryByLabelText('Temperature')).toBeNull()
  const start=screen.getByRole('button',{name:'Start distillation'})
  const check=screen.getByRole('button',{name:'Check settings'})
  expect(start).toBeDisabled()
  fireEvent.click(check)
  await waitFor(()=>expect(start).toBeEnabled())
  fireEvent.change(screen.getByLabelText('Teacher fraction'),{target:{value:'0.3'}})
  expect(start).toBeDisabled()
  fireEvent.click(check)
  await waitFor(()=>expect(start).toBeEnabled())
  const checked=vi.mocked(api.checkDistillation).mock.calls[1][0]
  expect(checked).toMatchObject({method:'minillm',mix:.3,student:'/student',teacher:'/teacher'})
  fireEvent.click(screen.getByRole('button',{name:'Download .ipynb'}))
  await screen.findByText('Export unavailable')
  expect(api.pipelineNotebook).toHaveBeenCalledWith('distillation',checked)
  fireEvent.click(start)
  await waitFor(()=>expect(monitor).toHaveBeenCalledOnce())
  expect(api.startDistillation).toHaveBeenCalledWith(checked)
  view.unmount()
  client.clear()
})
