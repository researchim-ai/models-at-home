import {fireEvent, render, screen} from '@testing-library/react'
import {QueryClient, QueryClientProvider} from '@tanstack/react-query'
import {afterEach, expect, it, vi} from 'vitest'
import i18n from '@/i18n'
import {api} from '@/api/client'
import {AlgorithmGuide} from '@/features/training/AlgorithmGuide'
import {ContextLesson} from '@/features/training/ContextLesson'
import type {PolicyOption} from '@/api/endpoints/pipelines'

afterEach(()=>vi.restoreAllMocks())

const en = {formula:'A = r', use:'Compare pairs', experiment:'Swap answers', diagnostic:'Check ordering'}
const ru = {formula:'A = r', use:'Сравните пары', experiment:'Замените ответы', diagnostic:'Проверьте порядок'}
const custom: PolicyOption = {
  id:'custom', label:'Custom method', description:'Learn from pairs', description_ru:'Метод по парам',
  guide:{ru,en}, mode:'pairs', native_only:true, text_defaults:{grpo_kl_weight:0,grpo_clip_eps_high:.2},
  examples:{llm:{prompt:'Q'},vlm:{prompt:'Q',image:'sky.jpg'}},
}

it('reads new methods from the registry, searches both languages and keeps the selected run unchanged', async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'trainingObjectives').mockResolvedValue([{...custom,id:'other',label:'Other method'},custom])
  const client = new QueryClient()
  render(<QueryClientProvider client={client}><AlgorithmGuide current="custom" kind="vlm"/></QueryClientProvider>)
  expect(await screen.findByText('Swap answers')).toBeVisible()
  expect(screen.getByText(/"image":"sky.jpg"/)).toBeVisible()
  fireEvent.click(screen.getByRole('button',{name:'Other method'}))
  expect(screen.getByRole('button',{name:/Custom method/})).toHaveAttribute('aria-pressed','false')
  const search = screen.getByRole('searchbox')
  fireEvent.change(search,{target:{value:'no such method'}})
  expect(screen.getByText(/No matches/)).toBeVisible()
  fireEvent.change(search,{target:{value:'Сравните пары'}})
  expect(screen.getByRole('button',{name:/In use/})).toHaveTextContent('Custom method')
  client.clear()
})

it('updates an open lesson when the user changes architecture', async()=>{
  await i18n.changeLanguage('ru')
  const load = vi.spyOn(api,'trainingGuides').mockResolvedValue({world:{
    a:{label:'First',en,ru}, b:{label:'Second',en,ru:{...ru,experiment:'Сравните прогнозы'}},
  }})
  const client = new QueryClient()
  const view = (id:string)=><QueryClientProvider client={client}><ContextLesson area="world" id={id}/></QueryClientProvider>
  const {rerender}=render(view('a'))
  fireEvent.click(await screen.findByText(/First/))
  expect(screen.getByText('Замените ответы')).toBeVisible()
  rerender(view('b'))
  expect(screen.getByText('Сравните прогнозы')).toBeVisible()
  expect(load).toHaveBeenCalledTimes(1)
  client.clear()
})
