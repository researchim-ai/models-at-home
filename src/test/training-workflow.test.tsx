import {render, screen, fireEvent} from '@testing-library/react'
import {describe,it,expect} from 'vitest'
import i18n from '@/i18n'
import {TrainingWorkflow} from '@/features/training'
import {ConfigPanel,openTrainingSettings} from '@/components/layout/ConfigPanel'

describe('training preparation states',()=>{
 it('never treats selected model and dataset paths as successful validation',async()=>{
  await i18n.changeLanguage('en')
  render(<TrainingWorkflow model="model.safetensors" data="train.jsonl" verification="pending"/>)
  expect(screen.getByText('Not checked')).toBeInTheDocument()
  expect(screen.queryByText('Checks passed')).not.toBeInTheDocument()
  expect(screen.getByText(/Check data and resources before starting/)).toBeInTheDocument()
 })
 it.each(['/home/user/episodes/train.jsonl',String.raw`C:\data\episodes\train.jsonl`])('keeps the name visible for %s',path=>{
  render(<TrainingWorkflow model="ACT" data={path} verification="pending"/>)
  expect(screen.getByText('train.jsonl')).toHaveAttribute('title',path)
 })
 it('removes the passed indication when the caller invalidates a check',async()=>{
  await i18n.changeLanguage('en')
  const {rerender}=render(<TrainingWorkflow model="model" data="first.jsonl" verification="passed"/>)
  expect(screen.getByText('Checks passed')).toBeInTheDocument()
  rerender(<TrainingWorkflow model="model" data="changed.jsonl" verification="pending"/>)
  expect(screen.queryByText('Checks passed')).not.toBeInTheDocument()
  expect(screen.getByText('Not checked')).toBeInTheDocument()
 })
 it('opens the actual settings panel and disables configuration while training',async()=>{
  await i18n.changeLanguage('en')
  const {rerender}=render(<><ConfigPanel><input aria-label="Model path"/></ConfigPanel><TrainingWorkflow model="" data="" verification="pending" onConfigure={openTrainingSettings}/></>)
  expect(screen.getByRole('button',{name:'Training settings'})).toHaveAttribute('aria-expanded','false')
  fireEvent.click(screen.getByRole('button',{name:'Configure'}))
  expect(screen.getByRole('button',{name:'Training settings'})).toHaveAttribute('aria-expanded','true')
  rerender(<TrainingWorkflow model="model" data="train.jsonl" verification="passed" running onConfigure={openTrainingSettings}/>)
  expect(screen.getByRole('button',{name:'Configure'})).toBeDisabled()
  expect(screen.getByText('Training in progress')).toBeInTheDocument()
 })
})
