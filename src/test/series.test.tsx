import {fireEvent, render, screen} from '@testing-library/react'
import {QueryClient, QueryClientProvider} from '@tanstack/react-query'
import {MemoryRouter} from 'react-router-dom'
import {afterEach, expect, it, vi} from 'vitest'
import i18n from '@/i18n'
import {api} from '@/api/client'
import {SeriesBuilder} from '@/features/training/SeriesBuilder'
import {CalibrationPanel} from '@/features/rewards/CalibrationPanel'

afterEach(()=>vi.restoreAllMocks())

it('requires a fresh preview after editing the series and links to the queue',async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([])
  const plan = vi.spyOn(api,'labSeries').mockImplementation(async body=>({
    jobs:2, variants:[],series_id:('preview' in body && body.preview)?null:'queued',
  }))
  render(<QueryClientProvider client={new QueryClient()}><MemoryRouter>
    <SeriesBuilder kind="world" config={{architecture:'rssm',learning_rate:.001,device:'cpu'}}/>
  </MemoryRouter></QueryClientProvider>)
  fireEvent.click(screen.getByText(/Experiment series/))
  fireEvent.click(await screen.findByText('Preview series'))
  await screen.findByText(/Add to queue/)
  fireEvent.change(screen.getByLabelText(/Seed ·/),{target:{value:'12, 13'}})
  expect(screen.queryByText(/Add to queue/)).toBeNull()
  fireEvent.click(screen.getByText('Preview series'))
  fireEvent.click(await screen.findByText(/Add to queue/))
  expect(await screen.findByRole('link')).toHaveAttribute('href','/jobs')
  expect(plan).toHaveBeenLastCalledWith(expect.objectContaining({preview:false,algorithms:['rssm'],resource:'cpu',seeds:[12,13]}))
})

it('only transfers calibrated weights on request',async()=>{
  const apply = vi.fn()
  const stats={count:1,before:0,after:1,ties:0,mean_gap:.5}
  const terms=[{id:'exact_match',weight:1}]
  vi.spyOn(api,'calibrateRewards').mockResolvedValue({recipe:{terms},train:stats,validation:stats})
  render(<CalibrationPanel kind="llm" terms={[{id:'exact_match',weight:-1}]} l={(_,en)=>en} disabled={false} apply={apply}/>)
  fireEvent.click(screen.getByText(/Reward model/))
  fireEvent.click(screen.getByText('Fit weights'))
  const use = await screen.findByText('Use weights in editor')
  expect(apply).not.toHaveBeenCalled()
  fireEvent.click(use)
  expect(apply).toHaveBeenCalledWith(terms)
})

it('previews paired JEPA runs for a CPU blueprint without policy settings', async () => {
  await i18n.changeLanguage('en')
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([])
  const plan = vi.spyOn(api,'labSeries').mockResolvedValue({jobs:3,variants:[],series_id:null})
  const config = {architecture:'blueprint_vlm', device:'cpu', val_data_path:'val.jsonl',
    vision_component:{id:'a'.repeat(32), sha256:'b'.repeat(64), method:'ijepa', frozen:true}}
  render(<QueryClientProvider client={new QueryClient()}><MemoryRouter>
    <SeriesBuilder kind="vlm" config={config}/>
  </MemoryRouter></QueryClientProvider>)
  fireEvent.click(screen.getByText(/Experiment series/))
  fireEvent.click(await screen.findByLabelText(/Compare scratch/))
  expect(screen.queryByLabelText(/Random subset/)).toBeNull()
  fireEvent.click(screen.getByText('Preview series'))
  await screen.findByText(/Add to queue/)
  expect(plan).toHaveBeenCalledWith(expect.objectContaining({
    preview:true, compare_vision:true, resource:'cpu', algorithms:['blueprint_vlm'], payload:config,
  }))
})
