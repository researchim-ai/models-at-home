import {fireEvent, render, screen, waitFor} from '@testing-library/react'
import {QueryClient, QueryClientProvider} from '@tanstack/react-query'
import {afterEach, expect, it, vi} from 'vitest'
import i18n from '@/i18n'
import {api} from '@/api/client'
import {AlgorithmPlayground} from '@/features/training/AlgorithmPlayground'
import {PreferencePanel} from '@/features/training/PreferencePanel'
import type {PolicyOption} from '@/api/endpoints/pipelines'
import {preferenceDefaults} from '@/features/training/preferences'

afterEach(()=>vi.restoreAllMocks())

const custom: PolicyOption = {
  id:'custom', label:'Custom pair loss', description:'Pairs', description_ru:'Пары',
  mode:'pairs', native_only:true, text_defaults:{grpo_kl_weight:0,grpo_clip_eps_high:.2},
  controls:[{key:'preference_beta',label:'τ',min:.1,max:4,step:.1,default:.4}],
}

it('renders parameter defaults and bounds from an unknown pair extension', async()=>{
  await i18n.changeLanguage('en')
  const change = vi.fn()
  expect(preferenceDefaults(custom).preference_beta).toBe(.4)
  render(<PreferencePanel policy={custom} settings={{}} change={change}/>)
  const slider = screen.getByLabelText('τ')
  expect(slider).toHaveValue('0.4')
  expect(slider).toHaveAttribute('max','4')
  fireEvent.change(slider,{target:{value:'0.8'}})
  expect(change).toHaveBeenCalledWith({preference_beta:.8})
})

it('compares only compatible methods and hides stale results when inputs change', async()=>{
  await i18n.changeLanguage('en')
  const rollout:PolicyOption={...custom,controls:[],mode:'rollout',id:'grpo',label:'GRPO',example_rewards:[0,1]}
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([rollout,{...rollout,id:'ngu',label:'NGU',retry:true},custom])
  const send = vi.spyOn(api,'playground').mockResolvedValue([{id:'grpo',skipped:'tie'}])
  const client = new QueryClient()
  render(<QueryClientProvider client={client}><AlgorithmPlayground/></QueryClientProvider>)
  fireEvent.click(await screen.findByRole('button',{name:'NGU'}))
  expect(screen.queryByRole('button',{name:'Custom pair loss'})).toBeNull()
  fireEvent.change(screen.getByLabelText('Expired failures'),{target:{value:'4'}})
  fireEvent.click(screen.getByRole('button',{name:'Calculate'}))
  await waitFor(()=>expect(send.mock.calls[0][0]).toMatchObject({methods:['grpo','ngu'],expired:4,lengths:[3,3]}))
  expect(await screen.findByText(/All rewards tied/)).toBeVisible()
  fireEvent.change(screen.getByLabelText(/Response lengths/),{target:{value:'3,0'}})
  expect(screen.queryByText(/All rewards tied/)).toBeNull()
  expect(screen.getByRole('button',{name:'Calculate'})).toBeDisabled()
  client.clear()
})

it('renders extension parameters in training and sends them separately in Playground', async()=>{
  await i18n.changeLanguage('en')
  const policy:PolicyOption={...custom,mode:'rollout',controls:[],example_rewards:[0,1],
    parameters:[{key:'cap',label:'Score cap',label_ru:'Предел',min:0,max:4,step:.1,default:1}]}
  const change=vi.fn()
  const view=render(<PreferencePanel policy={policy} settings={{}} change={change}/>)
  fireEvent.change(screen.getByLabelText('Score cap'),{target:{value:'2'}})
  expect(change).toHaveBeenCalledWith({policy_params:{cap:2}})
  view.unmount()
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([policy])
  const send=vi.spyOn(api,'playground').mockResolvedValue([{id:policy.id,skipped:'tie'}])
  const client=new QueryClient()
  render(<QueryClientProvider client={client}><AlgorithmPlayground/></QueryClientProvider>)
  fireEvent.change(await screen.findByLabelText('Score cap'),{target:{value:'1.2'}})
  fireEvent.click(screen.getByRole('button',{name:'Calculate'}))
  await waitFor(()=>expect(send.mock.calls[0][0].parameters).toEqual({custom:{cap:1.2}}))
  expect(change).toHaveBeenCalledTimes(1)
  client.clear()
})

it('shows actual numeric output, token derivatives and a switchable loss curve',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([custom])
  vi.spyOn(api,'playground').mockResolvedValue([{
    id:'custom',loss:.6931,indices:[0,1],advantages:null,uniform:false,
    gradients:[[-.2,-.1,-.1],[.2,.1,.1]],curve:[{x:0,loss:.6931,gradient:-.4}],
  }])
  const client=new QueryClient()
  render(<QueryClientProvider client={client}><AlgorithmPlayground/></QueryClientProvider>)
  fireEvent.click(await screen.findByRole('button',{name:'Calculate'}))
  expect(await screen.findByText('Loss 0.6931')).toBeVisible()
  fireEvent.change(screen.getByLabelText('Chart metric'),{target:{value:'gradient'}})
  expect(screen.getByLabelText('Chart metric')).toHaveValue('gradient')
  fireEvent.click(screen.getByText(/#1 · Σ∇/))
  expect(screen.getByText('-0.2, -0.1, -0.1')).toBeVisible()
  client.clear()
})
