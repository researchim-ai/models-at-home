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
  localStorage.removeItem('mah.parameters.v1/llm/grpo/steps')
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
  expect(apply).toHaveBeenCalledWith({ batch_size: 2 })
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

it('applies only checked fields and preserves subsequent manual edits on undo', async () => {
  await i18n.changeLanguage('en')
  const apply = vi.fn()
  const view = (batch_size: number, learning_rate: number, max_steps: number) =>
    <ParameterSets kind="vlm" config={{ ...vlm, batch_size, learning_rate, max_steps }} apply={apply} />
  const { rerender } = render(view(2, 0.00002, 100))
  fireEvent.click(screen.getByText('Parameter sets'))
  fireEvent.change(screen.getByLabelText('Set name'), { target: { value: 'baseline' } })
  fireEvent.click(screen.getByText('Save current'))
  rerender(view(4, 0.0001, 200))
  fireEvent.click(screen.getByText('Clear selection'))
  expect(screen.getByText('Apply · 0')).toBeDisabled()
  fireEvent.click(screen.getByText('Select all'))
  fireEvent.click(screen.getByLabelText('max steps'))
  fireEvent.click(screen.getByText('Apply · 2'))
  expect(apply).toHaveBeenLastCalledWith({ batch_size: 2, learning_rate: 0.00002 })
  rerender(view(2, 0.00002, 200))
  expect(screen.getByText('Undo apply · 2')).toBeEnabled()
  rerender(view(7, 0.00002, 200))
  fireEvent.click(screen.getByText('Undo apply · 1'))
  expect(apply).toHaveBeenLastCalledWith({ learning_rate: 0.0001 })
  expect(screen.queryByText(/Undo apply/)).toBeNull()
})

it('rejects a partial GRPO batch that exceeds the available completions', async () => {
  await i18n.changeLanguage('en')
  const apply = vi.fn()
  const view = (grpo_train_batch_size: number, grpo_group_size: number) =>
    <ParameterSets kind="llm" apply={apply} config={{
      stage: 'grpo', learning_rate: 1e-5, max_steps: 100, warmup_steps: 0,
      gradient_accumulation: 1, grpo_max_new_tokens: 128, grpo_prompt_batch_size: 1,
      grpo_max_prompts: 100, grpo_temperature: 1, grpo_train_batch_size, grpo_group_size,
    }} />
  const { rerender } = render(view(8, 8))
  fireEvent.click(screen.getByText('Parameter sets'))
  fireEvent.change(screen.getByLabelText('Set name'), { target: { value: 'group' } })
  fireEvent.click(screen.getByText('Save current'))
  rerender(view(2, 2))
  fireEvent.click(screen.getByLabelText('grpo group size'))
  expect(screen.getByText('Apply · 1')).toBeDisabled()
  expect(screen.getByRole('alert')).toHaveTextContent('prompt batch size')
  fireEvent.click(screen.getByLabelText('grpo group size'))
  fireEvent.click(screen.getByText('Apply · 2'))
  expect(apply).toHaveBeenCalledWith({ grpo_group_size: 8, grpo_train_batch_size: 8 })
})

it('only resets worker overrides for the selected GRPO fields', () => {
  expect(llmPatch({ grpo_train_batch_size: 2 }, true)).toEqual({ batch_size: 2, grpo_train_batch_size: 2 })
  expect(llmPatch({ learning_rate: .001 }, true)).toEqual({ learning_rate: .001, grpo_learning_rate: 0 })
  expect(llmPatch({ max_steps: 12 }, true)).toEqual({ max_steps: 12, grpo_max_steps: 0, grpo_max_optim_steps: 0 })
})

it('isolates pair settings and keeps a zero SimPO margin', () => {
  const values = { ...vlm, stage: 'vlm_grpo', grpo_algorithm: 'simpo', preference_beta: 2.5, preference_margin: 0 }
  const context = parameterScope('vlm', values, {
    id:'simpo',label:'SimPO',mode:'pairs',description:'',description_ru:'',native_only:true,
    text_defaults:{grpo_kl_weight:0,grpo_clip_eps_high:.2},
    controls:[{key:'preference_beta',label:'β',default:2,min:.01,max:10,step:.01},
              {key:'preference_margin',label:'γ',default:1,min:0,max:10,step:.05}],
  })
  const set = { version: 1, scope: context.scope, name: 'pairs', values: context.values }
  expect(validSet(set, context)).toBe(true)
  expect(context.fields).toContain('preference_margin')
  expect(context.fields).not.toContain('grpo_group_size')
  expect(validSet(set, parameterScope('vlm', { ...values, grpo_algorithm: 'dpo' }))).toBe(false)
})
