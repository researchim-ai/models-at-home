import {fireEvent,render,screen} from '@testing-library/react'
import {afterEach,it,expect,vi} from 'vitest'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import i18n from '@/i18n'
import {api} from '@/api/client'
import {AdapterControls} from '@/features/training/AdapterControls'
import {AdapterComparison} from '@/features/training/AdapterComparison'
import {useTrainingStore} from '@/stores/trainingStore'
import type {TrainingRun} from '@/api/types'

afterEach(()=>{vi.restoreAllMocks();useTrainingStore.getState().resetConfig()})

it('uses the adapter library and gates unsupported backends and objectives',async()=>{
  await i18n.changeLanguage('en')
  const lesson={formula:'B = λA',use:'Scale',experiment:'Compare',diagnostic:'Verify'}
  vi.spyOn(api,'adapterMethods').mockResolvedValue(['lora','loraplus','rslora','adalora','dora'].map(id=>({
    id,label:id,paper:'2402.12354',ru:lesson,en:lesson,
  })))
  const change=vi.fn()
  const client=new QueryClient()
  const page=(stage:string,backend:string,variant:string)=><QueryClientProvider client={client}>
    <AdapterControls settings={{peft_variant:variant}} change={change} stage={stage} backend={backend} lr={.001} vision/>
  </QueryClientProvider>
  const view=render(page('vlm_grpo','transformers','loraplus'))
  expect(await screen.findByRole('option',{name:'adalora'})).toBeDisabled()
  expect(screen.getByText('A 1.00e-3 · B 1.60e-2')).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('B learning rate multiplier'),{target:{value:'4'}})
  expect(change).toHaveBeenCalledWith({loraplus_ratio:4})
  view.rerender(page('sft','unsloth','lora'))
  expect(screen.getByRole('option',{name:'dora'})).toBeDisabled()
  expect(screen.getByRole('option',{name:'rslora'})).toBeEnabled()
  view.rerender(page('sft','models-at-home','adalora'))
  expect(screen.getByRole('option',{name:'adalora'})).toBeEnabled()
  fireEvent.change(screen.getByLabelText('Target average rank'),{target:{value:'3'}})
  expect(change).toHaveBeenCalledWith({adalora_target_r:3})
  view.unmount()
  client.clear()
})

it('does not silently carry an advanced adapter into full training or a new stage',()=>{
  const {setStage,updateConfig}=useTrainingStore.getState()
  setStage('sft')
  updateConfig({tuning_method:'lora',peft_variant:'adalora',training_mode:'steps'})
  expect(useTrainingStore.getState().config.peft_variant).toBe('adalora')
  setStage('grpo')
  expect(useTrainingStore.getState().config.peft_variant).toBeUndefined()
  updateConfig({peft_variant:'dora',tuning_method:'lora'})
  updateConfig({tuning_method:'full'})
  expect(useTrainingStore.getState().config.peft_variant).toBeUndefined()
})

it('only compares finished adapter runs at the same budget on the same data',async()=>{
  await i18n.changeLanguage('en')
  const run=(name:string,steps:number,path:string)=>({
    stage:'sft',status:'completed',current_step:steps,run_id:name,config:{model_path:'/model',dataset_path:path,lora_r:8},
    adapter:{name,loss:.1234,elapsed:56,trainable:100},
  } as TrainingRun)
  render(<AdapterComparison stage="sft" runs={[run('LoRA',10,'a'),run('DoRA',10,'a'),run('LoRA+',20,'a'),run('rsLoRA',10,'b')]}/>)
  expect(screen.getAllByRole('row',{hidden:true})).toHaveLength(3)
  expect(screen.queryByText('rsLoRA')).toBeNull()
  expect(screen.queryByText('LoRA+')).toBeNull()
})
