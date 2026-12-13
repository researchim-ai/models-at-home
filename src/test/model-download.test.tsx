import {beforeEach,afterEach,it,expect,vi} from 'vitest'
import {render,screen,fireEvent,waitFor,cleanup} from '@testing-library/react'
import {ModelDownload} from '@/components/models/ModelDownload'
import {api} from '@/api/client'
import i18n from '@/i18n'
beforeEach(async()=>{await i18n.changeLanguage('ru')})
afterEach(()=>{cleanup();vi.restoreAllMocks()})
it('starts a selected repo, polls progress and reports its local snapshot',async()=>{
 const start=vi.spyOn(api,'ensureModelDownload').mockResolvedValue({id:'one',status:'downloading',total_files:2,total_bytes:20,completed_bytes:10,current_file:'weights.safetensors'})
 vi.spyOn(api,'modelDownloadStatus').mockResolvedValue({id:'one',status:'ready',path:'/cache/one'})
 const ready=vi.fn();render(<ModelDownload repoId="lerobot/smolvla_base" auto onReady={ready}/>)
 await waitFor(()=>expect(start).toHaveBeenCalledWith(expect.objectContaining({repo_id:'lerobot/smolvla_base',start:true})))
 expect(await screen.findByText('weights.safetensors')).toBeInTheDocument()
 await waitFor(()=>expect(ready).toHaveBeenCalledWith('/cache/one'),{timeout:2500})
 expect(screen.getByText('Веса скачаны на диск')).toBeInTheDocument()
})
it('only checks the cache until selected and retries failed downloads',async()=>{
 const start=vi.spyOn(api,'ensureModelDownload').mockResolvedValueOnce({id:'one',status:'error',error:'Access denied: HF_TOKEN'}).mockResolvedValue({id:'one',status:'ready',path:'/cache/one'})
 render(<ModelDownload repoId="test/gated"/>)
 expect(await screen.findByRole('alert')).toHaveTextContent('HF_TOKEN')
 expect(start).toHaveBeenCalledWith(expect.objectContaining({start:false}))
 fireEvent.click(screen.getByRole('button',{name:'Скачать / повторить'}))
 expect(await screen.findByText('/cache/one')).toBeInTheDocument()
 expect(start).toHaveBeenLastCalledWith(expect.objectContaining({start:true}))
})
it('ignores a stale selection and does not carry a retry to a typed source',async()=>{
 let resolveOld!:(value:any)=>void
 const start=vi.spyOn(api,'ensureModelDownload').mockImplementationOnce(()=>new Promise(resolve=>{resolveOld=resolve})).mockResolvedValue({id:'new',status:'missing'})
 const ready=vi.fn();const view=render(<ModelDownload repoId="test/old" auto onReady={ready}/>)
 view.rerender(<ModelDownload repoId="test/new" onReady={ready}/>)
 await waitFor(()=>expect(start).toHaveBeenLastCalledWith(expect.objectContaining({repo_id:'test/new',start:false})))
 resolveOld({id:'old',status:'ready',path:'/cache/old'})
 await waitFor(()=>expect(screen.getByText('Веса ещё не скачаны')).toBeInTheDocument())
 expect(ready).not.toHaveBeenCalled()
 fireEvent.click(screen.getByRole('button',{name:'Скачать / повторить'}))
 await waitFor(()=>expect(start).toHaveBeenLastCalledWith(expect.objectContaining({repo_id:'test/new',start:true})))
 view.rerender(<ModelDownload repoId="test/typed" onReady={ready}/>)
 await waitFor(()=>expect(start).toHaveBeenLastCalledWith(expect.objectContaining({repo_id:'test/typed',start:false})))
})
it('passes the selected DIAMOND game and allows cancellation',async()=>{
 vi.spyOn(api,'ensureModelDownload').mockResolvedValue({id:'world',status:'queued'})
 const cancel=vi.spyOn(api,'cancelModelDownload').mockResolvedValue({id:'world',status:'queued'})
 render(<ModelDownload worldModelId="diamond_atari" game="Pong" auto/>)
 fireEvent.click(await screen.findByRole('button',{name:'Остановить скачивание'}))
 await waitFor(()=>expect(cancel).toHaveBeenCalledWith('world'))
 expect(api.ensureModelDownload).toHaveBeenCalledWith(expect.objectContaining({world_model_id:'diamond_atari',game:'Pong',start:true}))
})
