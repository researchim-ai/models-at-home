import {afterEach,it,expect,vi} from 'vitest'
import {render,screen,fireEvent,waitFor,cleanup} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {CosmosLocal} from '@/pages/WorldFoundationModels'
import {api} from '@/api/client'
import '@/i18n'
import {cosmosInputErrors} from '@/api/cosmos-inputs'
vi.mock('@/components/models/ModelDownload',()=>({ModelDownload:()=>null}))
vi.mock('@/components/world/WorldResources',()=>({WorldResources:()=>null}))
const clients:QueryClient[]=[]
afterEach(()=>{cleanup();clients.splice(0).forEach(c=>c.clear());vi.restoreAllMocks()})
function show(){const client=new QueryClient({defaultOptions:{queries:{retry:false}}});clients.push(client);return render(<QueryClientProvider client={client}><CosmosLocal modelId="cosmos3_edge" gpuId={1} domains={{umi:10}} autoDownload={false}/></QueryClientProvider>)}
function example(){fireEvent.click(screen.getByRole('button',{name:'Подставить пример описания'}))}
async function image(){
 const file=new File([new Uint8Array([137,80,78,71])],'frame.png',{type:'image/png'})
 fireEvent.change(screen.getByLabelText('Начальный кадр'),{target:{files:[file]}})
 await waitFor(()=>expect(screen.queryByText('Добавьте изображение в поле «Начальный кадр».')).toBeNull())
}
it('requires only a prompt for text-to-video, checks it and generates the selected configuration',async()=>{
 const check=vi.spyOn(api,'preflightFoundation').mockResolvedValue({ready:true,checks:[]})
 const generate=vi.spyOn(api,'generateFoundation').mockRejectedValue(new Error('test job response'))
 show();expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeDisabled()
 expect(screen.getByText('Опишите видео в поле «Описание мира».')).toBeInTheDocument()
 expect(screen.queryByLabelText('Начальный кадр')).toBeNull()
 example();fireEvent.click(screen.getByRole('button',{name:'Проверить Cosmos'}))
 await waitFor(()=>expect(screen.getByRole('button',{name:'Сгенерировать видео'})).toBeEnabled())
 expect(check).toHaveBeenCalledWith(expect.objectContaining({task:'text2video',image_base64:'',gpu_ids:[1]}))
 fireEvent.click(screen.getByRole('button',{name:'Сгенерировать видео'}))
 await waitFor(()=>expect(generate).toHaveBeenCalledWith(expect.objectContaining({task:'text2video',gpu_ids:[1]})))
})
it('requires an uploaded image only in conditioning tasks and clears it when switching tasks',async()=>{
 show();example();fireEvent.change(screen.getByLabelText('Cosmos task'),{target:{value:'image2video'}})
 expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeDisabled()
 await image();expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeEnabled()
 fireEvent.change(screen.getByLabelText('Cosmos task'),{target:{value:'text2video'}})
 expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeEnabled()
 fireEvent.change(screen.getByLabelText('Cosmos task'),{target:{value:'image2video'}})
 expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeDisabled()
})
it('checks action dimensions and numeric constraints before calling the backend',async()=>{
 const check=vi.spyOn(api,'preflightFoundation')
 show();example();fireEvent.change(screen.getByLabelText('Cosmos task'),{target:{value:'forward_dynamics'}});await image()
 const editor=screen.getByLabelText('Cosmos raw actions')
 fireEvent.change(editor,{target:{value:JSON.stringify(Array.from({length:4},()=>[0,0]))}})
 expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeDisabled()
 expect(screen.getByText(/каждая строка действий должна содержать 10/)).toBeInTheDocument()
 fireEvent.change(editor,{target:{value:JSON.stringify(Array.from({length:4},()=>Array(10).fill(0)))}})
 expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeEnabled()
 fireEvent.change(screen.getByLabelText('num_frames'),{target:{value:'50'}})
 expect(screen.getByRole('button',{name:'Проверить Cosmos'})).toBeDisabled()
 expect(check).not.toHaveBeenCalled()
})
it('invalidates a successful preflight on edits and when a repeated check fails',async()=>{
 const check=vi.spyOn(api,'preflightFoundation').mockResolvedValue({ready:true,checks:[]})
 show();example();fireEvent.click(screen.getByRole('button',{name:'Проверить Cosmos'}))
 await waitFor(()=>expect(screen.getByRole('button',{name:'Сгенерировать видео'})).toBeEnabled())
 fireEvent.change(screen.getByLabelText('World prompt'),{target:{value:'Another scene'}})
 expect(screen.getByRole('button',{name:'Сгенерировать видео'})).toBeDisabled()
 fireEvent.click(screen.getByRole('button',{name:'Проверить Cosmos'}))
 await waitFor(()=>expect(screen.getByRole('button',{name:'Сгенерировать видео'})).toBeEnabled())
 check.mockRejectedValue(new Error('Runtime unavailable'))
 fireEvent.click(screen.getByRole('button',{name:'Проверить Cosmos'}))
 expect(await screen.findByRole('alert')).toHaveTextContent('Runtime unavailable')
 expect(screen.getByRole('button',{name:'Сгенерировать видео'})).toBeDisabled()
})
it('rejects malformed or nonnumeric action matrices',()=>{
 const c={task:'forward_dynamics',prompt:'scene',num_frames:49,width:448,inference_steps:20,domain:'umi'}
 expect(cosmosInputErrors(c,'image','not-json',{umi:10})).toEqual(['Действия должны быть корректным JSON-массивом.'])
 expect(cosmosInputErrors(c,'image',JSON.stringify(Array.from({length:4},()=>Array(10).fill('0'))),{umi:10})).toHaveLength(1)
})
