import {afterEach,expect,it,vi} from 'vitest'
import {fireEvent,render,screen} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {api} from '@/api/client'
import {PolicyInspector} from '@/features/training/PolicyInspector'
import i18n from '@/i18n'

afterEach(()=>vi.restoreAllMocks())

it('loads only on demand and compares the entire original group without changing the saved step',async()=>{
  await i18n.changeLanguage('en')
  const history=vi.spyOn(api,'policySteps').mockResolvedValue({steps:[8,7],snapshot:{
    step:8,version:7,algorithm:'grpo',max_age:1,responses:1,zero_advantages:0,tokens:1,outside:0,low:.8,high:1.2,mean_abs_delta:0,
    groups:{'3':{size:2,index:10,prompt:'color?',rewards:[1,0]}},
    rows:[{group:'3',position:1,version:6,reward:0,advantage:-.5,weight:1,text:'blue',shortened:false,
      tokens:1,outside:0,loss:0,ids:[4,7],mask:[true,false],old:[-2,-3],current:[-2,-1],reference:null,sampler:null,sampler_gap:null}],
  }})
  const compare=vi.spyOn(api,'compareAdvantages').mockResolvedValue([{id:'rank_grpo',advantages:[0,0]}])
  const cache=new QueryClient()
  render(<QueryClientProvider client={cache}><PolicyInspector runId="run_test"/></QueryClientProvider>)
  expect(history).not.toHaveBeenCalled()
  fireEvent.click(screen.getByText('Post-training inspector'))
  await screen.findByText('color?')
  fireEvent.click(screen.getByText(/Log probabilities/))
  expect(screen.getByText('Environment')).toBeInTheDocument()
  fireEvent.click(screen.getByText(/Compare advantages/))
  fireEvent.change(screen.getAllByRole('spinbutton')[1],{target:{value:'1'}})
  fireEvent.click(screen.getByRole('button',{name:'Recalculate'}))
  await screen.findByText('rank grpo')
  expect(compare).toHaveBeenCalledWith(['grpo','dr_grpo','loo_grpo','rank_grpo'],[1,1])
  fireEvent.click(screen.getByText('Original rewards'))
  expect(screen.getAllByRole('spinbutton')[1]).toHaveValue(0)
  fireEvent.change(screen.getByLabelText('Optimizer step'),{target:{value:'7'}})
  expect(history).toHaveBeenLastCalledWith('run_test',7)
  cache.clear()
})
