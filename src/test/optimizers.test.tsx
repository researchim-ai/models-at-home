import { fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { expect, it, vi } from 'vitest'
import { OptimizerControls } from '@/features/training/OptimizerControls'
import { availableOptimizer } from '@/features/training/optimizers'
import { OptimizerComparison } from '@/features/training/OptimizerComparison'
import type { TrainingRun } from '@/api/types'
import i18n from '@/i18n'

it('disables incompatible optimizers in text and vision modes', () => {
  expect(availableOptimizer('muon', { tuning_method: 'lora' })).toBe(false)
  expect(availableOptimizer('galore', { parallel_mode: 'fsdp' })).toBe(false)
  expect(availableOptimizer('adafactor', { tuning_method: 'lora' })).toBe(true)
  expect(availableOptimizer('adafactor', { stage: 'vlm_grpo' })).toBe(false)
  expect(availableOptimizer('galore', { training_backend: 'unsloth' })).toBe(false)
})

it('shows optimizer settings and the selected lesson in VLM', async () => {
  await i18n.changeLanguage('en')
  const client = new QueryClient()
  client.setQueryData(['training', 'optimizers'], [{ id: 'galore', label: 'GaLore', en: { use: 'Projection' } }])
  const change = vi.fn()
  render(<QueryClientProvider client={client}>
    <OptimizerControls vision settings={{ optimizer: 'galore' }} change={change}/>
  </QueryClientProvider>)
  expect(screen.getByText('Projection')).toBeTruthy()
  fireEvent.change(screen.getByLabelText('Rank'), { target: { value: '8' } })
  expect(change).toHaveBeenCalledWith({ galore_rank: 8 })
  fireEvent.change(screen.getByLabelText('Optimizer'), { target: { value: 'muon' } })
  expect(change).toHaveBeenCalledWith({ optimizer: 'muon' })
})

it('compares only completed runs with matching settings and steps', () => {
  const run = (id: string, optimizer: string, step = 10, group = 'a') => ({
    run_id: id, status: 'completed', config: { optimizer }, current_step: step,
    optimizer_stats: { group, state: 42, peak: null },
  } as TrainingRun)
  render(<OptimizerComparison runs={[run('base', 'adamw'), run('projected', 'galore'),
    run('short', 'muon', 5), run('other', 'adafactor', 10, 'b')]}/>)
  expect(screen.getByText('projected')).toBeTruthy()
  expect(screen.queryByText('short')).toBeNull()
  expect(screen.queryByText('other')).toBeNull()
})
