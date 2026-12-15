import { MemoryRouter } from 'react-router-dom'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, expect, it, vi } from 'vitest'
import SelfSupervised from '@/pages/SelfSupervised'
import { api } from '@/api/client'
import i18n from '@/i18n'

afterEach(() => vi.restoreAllMocks())

it('requires a fresh preflight after configuration changes and submits the selected objective', async () => {
  await i18n.changeLanguage('en')
  const common = {frames: 1, en: 'text', ru: 'текст', formula: 'loss', paper: 'https://arxiv.org/abs/2301.08243'}
  vi.spyOn(api,'jepaCatalog').mockResolvedValue({
    ijepa: {...common, name:'I-JEPA', family:'masked'},
    lejepa: {...common, name:'LeJEPA', family:'sigreg'},
  })
  vi.spyOn(api,'jepaJobs').mockResolvedValue([])
  vi.spyOn(api,'jepaCheck').mockResolvedValue({device:'CPU',samples:128,parameters:100032,peak_mib:null,seconds:.1,loss:.5,preview:'demo.png'})
  const start = vi.spyOn(api,'jepaStart').mockResolvedValue({id:'job'})
  render(<QueryClientProvider client={new QueryClient()}><MemoryRouter><SelfSupervised/></MemoryRouter></QueryClientProvider>)
  await screen.findByText('text')
  const button = screen.getByRole('button',{name:'Start Training'})
  expect(button).toBeDisabled()
  fireEvent.click(screen.getByText('Check settings'))
  await waitFor(() => expect(button).toBeEnabled())
  fireEvent.change(screen.getByLabelText('Method'), {target:{value:'lejepa'}})
  expect(button).toBeDisabled()
  expect(screen.queryByLabelText('EMA')).toBeNull()
  expect(screen.getByLabelText('Regularization λ')).toBeTruthy()
  fireEvent.click(screen.getByText('Check settings'))
  await waitFor(() => expect(button).toBeEnabled())
  fireEvent.click(button)
  await waitFor(() => expect(start).toHaveBeenCalledWith(expect.objectContaining({method:'lejepa'})))
})
