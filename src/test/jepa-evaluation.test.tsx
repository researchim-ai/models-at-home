import { MemoryRouter } from 'react-router-dom'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, expect, it, vi } from 'vitest'
import SelfSupervised from '@/pages/SelfSupervised'
import { EmbeddingReport } from '@/features/jepa/EmbeddingReport'
import { api } from '@/api/client'
import type { EvaluationReport } from '@/api/endpoints/jepaEvaluation'
import i18n from '@/i18n'

afterEach(() => vi.restoreAllMocks())

it('selects a pinned checkpoint and waits for its download before evaluation', async () => {
  await i18n.changeLanguage('en')
  vi.spyOn(api,'jepaCatalog').mockResolvedValue({})
  vi.spyOn(api,'jepaJobs').mockResolvedValue([])
  vi.spyOn(api,'jepaEvaluations').mockResolvedValue([])
  vi.spyOn(api,'jepaEncoders').mockResolvedValue({
    'meta-image':{name:'I-JEPA', repo:'facebook/ijepa_vith14_1k',revision:'fixed',frames:1,gb:2.52,license:'CC BY-NC 4.0'},
  })
  const download = vi.spyOn(api,'ensureModelDownload').mockResolvedValue({status:'ready',id:'ready',path:'/cache'})
  const start = vi.spyOn(api,'jepaEvaluate').mockResolvedValue({id:'job'})
  render(<QueryClientProvider client={new QueryClient()}><MemoryRouter><SelfSupervised/></MemoryRouter></QueryClientProvider>)
  fireEvent.click(screen.getByRole('tab',{name:'Evaluation'}))
  expect(screen.queryByLabelText('Method')).toBeNull()
  expect(screen.getByText('Evaluate')).toBeDisabled()
  await screen.findByText('Meta · I-JEPA')
  fireEvent.change(screen.getByLabelText('Encoder'),{target:{value:'meta-image'}})
  await waitFor(() => expect(download).toHaveBeenCalledWith(expect.objectContaining({
    repo_id:'facebook/ijepa_vith14_1k',revision:'fixed',start:true,
  })))
  await waitFor(() => expect(screen.getByText('Evaluate')).toBeEnabled())
  fireEvent.click(screen.getByText('Evaluate'))
  await waitFor(() => expect(start).toHaveBeenCalledWith(expect.objectContaining({encoder:'meta-image', k:5})))
})

it('switches errors by classifier and shows the nearest training example', async () => {
  await i18n.changeLanguage('en')
  const r: EvaluationReport = {
    settings:{encoder:'x',frames:1,source:'demo',batch_size:2,device:'cpu',gpu:0,k:1},
    variance:[.5,.4],train:2,test:1,classes:['cat','dog'],dimension:64,
    linear:{accuracy:0,balanced:0,confusion:[[0,1],[0,0]]},
    knn:{accuracy:1,balanced:1,confusion:[[1,0],[0,0]]},
    points:[
      {label:'dog',split:'train',name:'one',x:0,y:0},
      {label:'cat',split:'train',name:'two',x:1,y:0},
      {label:'cat',split:'test',name:'three',x:2,y:0,linear:'dog',knn:'cat',nearest:'two',cosine:.99},
    ],
  }
  render(<EmbeddingReport id="job" report={r}/>)
  fireEvent.change(screen.getByLabelText('Split'),{target:{value:'errors'}})
  expect(screen.getByText(/Nearest training sample · two/)).toBeTruthy()
  fireEvent.click(screen.getByRole('button',{name:/k-NN · k = 1/}))
  expect(screen.getByText('No points match the filter.')).toBeTruthy()
})
