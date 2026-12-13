import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { beforeEach, afterEach, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { api } from '@/api/client'
import { StudyCenter } from '@/pages/StudyCenter'

const clients: QueryClient[] = []
const docs = [{name:'Transformer',path:'en/transformer.md',source:'local' as const},{name:'LLM',path:'en/LLM.md',source:'local' as const}]
function mount() {
  const client = new QueryClient({defaultOptions:{queries:{retry:false},mutations:{retry:false}}})
  clients.push(client)
  return render(<QueryClientProvider client={client}><StudyCenter /></QueryClientProvider>)
}
beforeEach(async()=>{
  await i18n.changeLanguage('en')
  vi.spyOn(api,'studyIndex').mockResolvedValue({documents:docs})
  vi.spyOn(api,'studyDocument').mockImplementation(async path=>({content:`# ${path}`}))
})
afterEach(()=>{clients.splice(0).forEach(client=>client.clear());vi.restoreAllMocks()})

it('filters the library, clears search, and opens relative links inside the reader',async()=>{
  vi.mocked(api.studyDocument).mockImplementation(async path=>({content:path.includes('transformer')?'# Attention guide\n\n[Language models](LLM.md)':'# Language guide'}))
  mount()
  await screen.findByRole('button',{name:'Transformer'})
  fireEvent.change(screen.getByLabelText('Search documents'),{target:{value:'missing'}})
  expect(screen.getByText('No matching documents')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button',{name:'Clear search'}))
  fireEvent.click(screen.getByRole('button',{name:'Transformer'}))
  fireEvent.click(await screen.findByRole('link',{name:'Language models'}))
  await screen.findByRole('heading',{name:'Language guide'})
  expect(api.studyDocument).toHaveBeenLastCalledWith('en/LLM.md')
})

it('shows a failed catalog request and recovers without reloading Studio',async()=>{
  vi.mocked(api.studyIndex).mockRejectedValueOnce(new Error('Backend unavailable'))
  mount()
  await screen.findByRole('alert')
  expect(screen.queryByText('No documents yet')).toBeNull()
  fireEvent.click(screen.getByRole('button',{name:'Try again'}))
  await screen.findByRole('button',{name:'Transformer'})
  expect(screen.queryByRole('alert')).toBeNull()
})

it('keeps a newer article selected when an older request finishes last',async()=>{
  let resolveOld!: (data:{content:string})=>void
  vi.mocked(api.studyDocument).mockImplementation(path=>path.includes('transformer')?new Promise(resolve=>{resolveOld=resolve}):Promise.resolve({content:'# Latest article'}))
  mount()
  fireEvent.click(await screen.findByRole('button',{name:'Transformer'}))
  await waitFor(()=>expect(api.studyDocument).toHaveBeenCalledWith('en/transformer.md'))
  fireEvent.click(screen.getByRole('button',{name:'LLM'}))
  await screen.findByRole('heading',{name:'Latest article'})
  await act(async()=>resolveOld({content:'# Outdated article'}))
  expect(screen.queryByRole('heading',{name:'Outdated article'})).toBeNull()
  expect(screen.getByRole('heading',{name:'Latest article'})).toBeInTheDocument()
})

it('does not mix an old language catalog or document into the new language',async()=>{
  let resolveIndex!: (data:{documents:typeof docs})=>void
  vi.mocked(api.studyIndex).mockImplementation(lang=>lang==='en'?new Promise(resolve=>{resolveIndex=resolve}):Promise.resolve({documents:[{name:'Трансформер',path:'ru/transformer.md',source:'local'}]}))
  mount()
  await waitFor(()=>expect(api.studyIndex).toHaveBeenCalledWith('en'))
  await act(async()=>{await i18n.changeLanguage('ru')})
  await screen.findByRole('button',{name:'Трансформер'})
  await act(async()=>resolveIndex({documents:docs}))
  expect(screen.queryByRole('button',{name:'Transformer'})).toBeNull()
  expect(screen.getByLabelText('Поиск материалов')).toBeInTheDocument()
})

it('retries a document failure while keeping the library usable',async()=>{
  vi.mocked(api.studyDocument).mockRejectedValueOnce(new Error('Document unavailable'))
  mount()
  fireEvent.click(await screen.findByRole('button',{name:'Transformer'}))
  await screen.findByText('Could not open the document')
  fireEvent.click(screen.getByRole('button',{name:'Try again'}))
  await screen.findByRole('heading',{name:'en/transformer.md'})
  expect(screen.queryByRole('alert')).toBeNull()
})
