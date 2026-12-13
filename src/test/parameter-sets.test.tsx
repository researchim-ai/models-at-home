import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { useState } from 'react'
import i18n from '@/i18n'
import { ParameterSets } from '@/features/training/ParameterSets'
import { llmPatch, parameterScope, validSet } from '@/features/training/parameterSchema'
import { RewardSelect } from '@/features/training'
import { api } from '@/api/client'
import type { SecondaryReward } from '@/api/endpoints/pipelines'

const vlm = { stage: 'vlm_sft', batch_size: 2, max_steps: 100, learning_rate: 2e-5,
  model_path: '/private/model', dataset_path: '/private/data', gpu_ids: [3] }

afterEach(() => {
  localStorage.removeItem('mah.parameters.v1/vlm/vlm_sft/steps')
  vi.restoreAllMocks()
})

it('rejects unknown fields, wrong stages, invalid sizes and extra data', () => {
  const context = parameterScope('vlm', vlm)
  const set = { version: 1, scope: context.scope, name: 'small', values: context.values }
  expect(validSet(set, context)).toBe(true)
  expect(JSON.stringify(set)).not.toContain('private')
  expect(validSet(set, parameterScope('vlm', { ...vlm, stage: 'vlm_grpo' }))).toBe(false)
  for (const extra of [{ batch_size: -1 }, { batch_size: 17 }, { max_steps: 1.5 },
    { learning_rate: NaN }, { model_path: 'other' }, { batch_size: '2' }]) {
    expect(validSet({ ...set, values: { ...set.values, ...extra } }, context)).toBe(false)
  }
  expect(llmPatch({ num_epochs: 2 })).toEqual({ num_epochs: 2, epochs: 2 })
  expect(llmPatch({ grpo_train_batch_size: 3 }).batch_size).toBe(3)
})

it('compares saved settings and applies only after confirmation', async () => {
  await i18n.changeLanguage('en')
  const apply = vi.fn()
  const view = (batch_size: number) => <ParameterSets kind="vlm" config={{ ...vlm, batch_size }} apply={apply} />
  const { rerender } = render(view(2))
  fireEvent.click(screen.getByText('Parameter sets'))
  fireEvent.change(screen.getByLabelText('Set name'), { target: { value: 'sample' } })
  fireEvent.click(screen.getByText('Save current'))
  expect(localStorage.getItem('mah.parameters.v1/vlm/vlm_sft/steps')).not.toContain('private')
  rerender(view(4))
  fireEvent.change(screen.getByLabelText('Saved sets'), { target: { value: 'sample' } })
  expect(apply).not.toHaveBeenCalled()
  fireEvent.click(screen.getByText('Apply · 1'))
  expect(apply).toHaveBeenCalledWith({ batch_size: 2, max_steps: 100, learning_rate: 2e-5 })
})

it('previews the current reward mixture and hides stale scores on weight changes', async () => {
  await i18n.changeLanguage('en')
  vi.spyOn(api, 'trainingRewards').mockResolvedValue(['exact_match', 'token_f1'].map(id => ({
    id, label: id, api_only: false, native_only: false, mixable: true,
  })))
  const preview = vi.spyOn(api, 'previewReward').mockResolvedValue({ primary: 0, secondary: .5, total: .15 })
  const client = new QueryClient()
  function Editor() {
    const [secondary, change] = useState<SecondaryReward>()
    return <RewardSelect kind="llm" value="exact_match" secondary={secondary} onChange={(_, mix) => change(mix)} />
  }
  render(<QueryClientProvider client={client}><Editor /></QueryClientProvider>)
  fireEvent.change(await screen.findByLabelText('Second reward'), { target: { value: 'token_f1' } })
  fireEvent.click(screen.getByText('Test an example'))
  fireEvent.change(screen.getByLabelText('Reference'), { target: { value: 'red' } })
  fireEvent.change(screen.getByLabelText('Model answer'), { target: { value: 'red blue blue' } })
  fireEvent.click(screen.getByText('Calculate reward'))
  await waitFor(() => expect(preview).toHaveBeenCalledWith('llm', { primary: 'exact_match',
    secondary: { id: 'token_f1', percent: 30 }, answer: 'red blue blue', reference: 'red' }))
  expect(await screen.findByText('Total 0.150')).toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('Second reward weight'), { target: { value: '60' } })
  expect(screen.queryByText('Total 0.150')).toBeNull()
  client.clear()
})
