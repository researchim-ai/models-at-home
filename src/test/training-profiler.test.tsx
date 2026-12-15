import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it } from 'vitest'
import i18n from '@/i18n'
import { TrainingProfiler } from '@/features/training/TrainingProfiler'

const profile = {
  steps: 2,
  scoring_limit: 2,
  peak_allocated_mib: 3072,
  mean: { phases_ms: { generate: 750, gradients: 250 }, tokens_per_second: 40 },
  last: { phases_ms: { gradients: 125 }, tokens_per_second: null },
}

it('switches to an update from the buffer without showing stale generation data', async () => {
  await i18n.changeLanguage('en')
  render(<TrainingProfiler profile={profile} />)
  expect(screen.getByText('75%')).toBeTruthy()
  expect(screen.getByText('1.00 s')).toBeTruthy()
  expect(screen.getByText(/40.0 tok\/s/)).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Last step' }))
  expect(screen.getByText('100%')).toBeTruthy()
  expect(screen.queryByText(/Generation/)).toBeNull()
  expect(screen.getByText(/3.00 GiB/)).toBeTruthy()
})

it('supports legacy runs and CPU profiles', async () => {
  await i18n.changeLanguage('ru')
  const view = render(<TrainingProfiler />)
  expect(view.container.childElementCount).toBe(0)
  view.rerender(<TrainingProfiler profile={{ ...profile, peak_allocated_mib: null }} />)
  expect(screen.getByRole('region', { name: 'Время на шаг' })).toBeTruthy()
  expect(screen.queryByText(/VRAM/)).toBeNull()
})
