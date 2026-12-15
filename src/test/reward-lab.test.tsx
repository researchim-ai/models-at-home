import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { api } from '@/api/client'
import { RewardLab } from '@/features/rewards/RewardLab'
import { readSamples } from '@/features/rewards/library'

afterEach(() => {
  localStorage.removeItem('mah.reward-lab.v1.llm')
  vi.restoreAllMocks()
})

it('only saves or applies the scored formula, without persisting answers', async () => {
  await i18n.changeLanguage('en')
  const apply = vi.fn()
  const inspect = vi.spyOn(api, 'inspectRewards').mockResolvedValue({
    rows: [1, .5, 0].map(total => ({ total, parts: [] })), mean: .5, deviation: .408, warnings: [],
  })
  render(<RewardLab kind="llm" choices={[]} primary="exact_match" close={vi.fn()} apply={apply}/>)
  const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), {target:{value}})
  change('Formula presets','1')
  change('Formula name','test')
  change('Model answer','private text')
  const button = screen.getByText('Apply formula')
  const score = async () => {
    fireEvent.click(screen.getByText('Score all · 3'))
    await waitFor(() => expect(button).toBeEnabled())
  }
  expect(button).toBeDisabled()
  await score()
  fireEvent.click(screen.getByText('#2'))
  expect(screen.getByLabelText('Model answer')).toHaveValue('red blue blue')
  change('Weight Token F1','0.8')
  expect(button).toBeDisabled()
  expect(screen.getByText('Save')).toBeDisabled()
  await score()
  fireEvent.click(screen.getByText('Save'))
  const saved = localStorage.getItem('mah.reward-lab.v1.llm')
  expect(saved).toContain('token_f1')
  expect(saved).not.toContain('private text')
  expect(apply).not.toHaveBeenCalled()
  fireEvent.click(button)
  expect(apply).toHaveBeenCalledWith(inspect.mock.calls[1][1])
})

it('offers tool examples and preserves manual edits across presets', async () => {
  await i18n.changeLanguage('en')
  render(<RewardLab kind="vlm" choices={[]} primary="exact_match" close={vi.fn()} apply={vi.fn()}/>)
  const preset = screen.getByLabelText('Formula presets')
  fireEvent.change(preset, {target:{value:'2'}})
  const answer = screen.getByLabelText('Model answer') as HTMLTextAreaElement
  expect(JSON.parse(answer.value).name).toBe('sum')
  fireEvent.change(answer, {target:{value:'custom'}})
  fireEvent.change(preset, {target:{value:'0'}})
  expect(answer.value).toBe('custom')
})

it('reads numeric targets and rejects malformed rows with their index', () => {
  expect(readSamples('{"prediction":"1/2","answer":0.5}')).toEqual([{answer:'1/2',reference:'0.5'}])
  expect(() => readSamples('{"answer":"","reference":"x"}\n{}')).toThrow('#2')
})
