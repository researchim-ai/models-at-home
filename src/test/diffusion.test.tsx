import {act,fireEvent,render,screen,waitFor} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {beforeEach,afterEach,it,expect,vi} from 'vitest'
import {DiffusionStudio} from '@/pages/DiffusionStudio'
import {api} from '@/api/client'
import i18n from '@/i18n'
import type {DiffusionPreflight} from '@/api/diffusion-types'
const downloadState=vi.hoisted(()=>({current:null as null|{auto:boolean;onReady:(path:string)=>void}}))
vi.mock('@/components/models/ModelDownload',()=>({ModelDownload:(props:{auto:boolean;onReady:(path:string)=>void})=>{downloadState.current=props;return null}}))
const models=[
 {id:'native_unet',name:'Native U-Net',kind:'image' as const,family:'native_ddpm',methods:['full' as const],repo_id:'',revision:'',parameters:1000,description:'Train a U-Net',source:'https://arxiv.org/abs/2006.11239',license:'MIT'},
 {id:'native_ddpm',name:'Native DDPM',kind:'image' as const,family:'native_ddpm',methods:['full' as const],repo_id:'',revision:'',parameters:1000,description:'Train an image denoiser',source:'https://arxiv.org/abs/2006.11239',license:'MIT'},
 {id:'native_mdlm',name:'Masked diffusion LLM',kind:'text' as const,family:'native_mdlm',methods:['full' as const],repo_id:'',revision:'',parameters:1000,description:'Train masked text',source:'https://arxiv.org/abs/2406.07524',license:'MIT'},
 {id:'sdxl',name:'SDXL',kind:'image' as const,family:'sdxl',methods:[],repo_id:'test/sdxl',revision:'a'.repeat(40),parameters:1000,description:'Generation only',source:'https://huggingface.co/test/sdxl',license:'MIT'}]
const report:DiffusionPreflight={ready:true,checks:['Dataset checked'],resources:{blocked:false,device:'cpu',free_ram_gib:32,free_vram_gib:null,estimated_memory_gib:[1,2],disk_gib:1,disk_free_gib:100,reasons:[],note:'Estimate'}}
let client:QueryClient
beforeEach(async()=>{
 downloadState.current=null
 await i18n.changeLanguage('en')
 vi.spyOn(api,'diffusionCatalog').mockResolvedValue({models})
 vi.spyOn(api,'diffusionJobs').mockResolvedValue({runs:[]})
 vi.spyOn(api,'diffusionPreflight').mockResolvedValue(report)
 vi.spyOn(api,'startDiffusion').mockResolvedValue({run_id:'diffusion_test'})
 vi.spyOn(api,'diffusionJob').mockResolvedValue({run_id:'diffusion_test',config:{} as never,metrics:{status:'completed'},checkpoints:[],result:null,running:false})
 vi.spyOn(api,'diffusionExamples').mockResolvedValue({image_dataset:'/data/images.jsonl',text_dataset:'/data/text.jsonl'})
 client=new QueryClient({defaultOptions:{queries:{retry:false}}})
})
afterEach(()=>{client.clear();vi.restoreAllMocks()})
function mount(){return render(<QueryClientProvider client={client}><DiffusionStudio/></QueryClientProvider>)}

it('gates training on the current preflight and starts the exact selected configuration',async()=>{
 mount();await screen.findByRole('option',{name:'Native DDPM'})
 expect(screen.getByRole('tab',{name:'Launch'})).toHaveAttribute('aria-selected','true')
 const start=screen.getByRole('button',{name:'Start Training'})
 expect(start).toBeDisabled()
 fireEvent.change(screen.getByLabelText('Diffusion dataset'),{target:{value:'/data/train.jsonl'}})
 fireEvent.click(screen.getByRole('button',{name:'Check settings'}))
 await waitFor(()=>expect(start).toBeEnabled())
 fireEvent.change(screen.getByLabelText('Batch size'),{target:{value:'4'}})
 expect(start).toBeDisabled()
 fireEvent.click(screen.getByRole('button',{name:'Check settings'}))
 await waitFor(()=>expect(start).toBeEnabled())
 fireEvent.click(start)
 await waitFor(()=>expect(api.startDiffusion).toHaveBeenCalledWith(expect.objectContaining({operation:'train',model_id:'native_unet',batch_size:4,dataset_path:'/data/train.jsonl'})))
})

it('ignores stale preflight after switching from images to diffusion language models',async()=>{
 let complete!:(value:DiffusionPreflight)=>void
 vi.mocked(api.diffusionPreflight).mockReturnValue(new Promise(resolve=>{complete=resolve}))
 mount();await screen.findByRole('option',{name:'Native DDPM'})
 fireEvent.click(screen.getByRole('tab',{name:'Generate'}))
 fireEvent.click(screen.getByRole('button',{name:'Check data and resources'}))
 fireEvent.change(screen.getByLabelText('Diffusion modality'),{target:{value:'text'}})
 await act(async()=>complete(report))
 expect(screen.getByRole('button',{name:'Generate'})).toBeDisabled()
 expect(screen.getByLabelText('Diffusion model')).toHaveValue('native_mdlm')
})

it('does not offer training for a generation-only model and prepares demonstration paths',async()=>{
 mount();await screen.findByRole('option',{name:'SDXL'})
 fireEvent.change(screen.getByLabelText('Diffusion model'),{target:{value:'sdxl'}})
 expect(screen.getByRole('tab',{name:'Launch'})).toHaveAttribute('aria-selected','true')
 expect(screen.getByText(/Generation is available for this model/)).toBeInTheDocument()
 expect(screen.getByRole('button',{name:'Check settings'})).toBeDisabled()
 fireEvent.change(screen.getByLabelText('Diffusion model'),{target:{value:'native_ddpm'}})
 fireEvent.click(screen.getByRole('tab',{name:'Data'}))
 fireEvent.click(screen.getByRole('button',{name:'Prepare synthetic example'}))
 await waitFor(()=>expect(screen.getByLabelText('Diffusion dataset')).toHaveValue('/data/images.jsonl'))
})


it('keeps a trained full export selected when the original checkpoint cache reports ready',async()=>{
 vi.mocked(api.diffusionCatalog).mockResolvedValue({models:[...models,{...models.find(row=>row.id==='sdxl')!,id:'sd15',name:'SD15',family:'sd15',methods:['full']}]})
 const config={model_id:'sd15',operation:'train' as const,model_path:'/cache/base',adapter_path:'',dataset_path:'/data/train.jsonl',prompt:'a red square',device:'cpu' as const,image_size:32,seq_len:128,batch_size:1,max_steps:2,save_every:1,learning_rate:.0001,tuning_method:'full' as const,sampling_steps:4,max_new_tokens:8,temperature:0,guidance_scale:1,seed:42,cpu_offload:false,allow_model_code:false,resume_from_checkpoint:''}
 vi.mocked(api.diffusionJobs).mockResolvedValue({runs:[{run_id:'trained',config,metrics:{status:'completed'},result:{export_path:'/exports/trained/final_model'},checkpoints:[],running:false}]})
 mount();await screen.findByRole('option',{name:'SD15'})
 fireEvent.click(screen.getByRole('tab',{name:'History'}))
 fireEvent.click(await screen.findByRole('button',{name:'Use for generation'}))
 expect(screen.getByLabelText('Diffusion model path')).toHaveValue('/exports/trained/final_model')
 expect(downloadState.current?.auto).toBe(false)
 act(()=>downloadState.current?.onReady('/cache/original'))
 expect(screen.getByLabelText('Diffusion model path')).toHaveValue('/exports/trained/final_model')
})


it('offers a very small from-scratch model without a pretrained download',async()=>{
 mount();await screen.findByRole('option',{name:'Native U-Net'})
 expect(screen.getByText('From scratch · random weights')).toBeInTheDocument()
 expect(downloadState.current).toBeNull()
 fireEvent.change(screen.getByLabelText('Native diffusion size'),{target:{value:'nano'}})
 expect(screen.getByRole('tab',{name:'Launch'})).toHaveAttribute('aria-selected','true')
 fireEvent.change(screen.getByLabelText('Diffusion dataset'),{target:{value:'/data/images.jsonl'}})
 fireEvent.click(screen.getByRole('button',{name:'Check settings'}))
 await waitFor(()=>expect(api.diffusionPreflight).toHaveBeenCalledWith(expect.objectContaining({model_id:'native_unet',native_size:'nano',noise_schedule:'cosine',model_path:'',operation:'train'})))
 await waitFor(()=>expect(screen.getByRole('button',{name:'Start Training'})).toBeEnabled())
 fireEvent.change(screen.getByLabelText('Native diffusion size'),{target:{value:'small'}})
 expect(screen.getByRole('button',{name:'Start Training'})).toBeDisabled()
})


it('uses the text demonstration instruction when handing the trained model to generation',async()=>{
 mount();await screen.findByRole('option',{name:'Native U-Net'})
 fireEvent.change(screen.getByLabelText('Diffusion modality'),{target:{value:'text'}})
 fireEvent.click(screen.getByRole('tab',{name:'Data'}))
 fireEvent.click(screen.getByRole('button',{name:'Prepare synthetic example'}))
 await waitFor(()=>expect(screen.getByLabelText('Diffusion dataset')).toHaveValue('/data/text.jsonl'))
 fireEvent.click(screen.getByRole('tab',{name:'Generate'}))
 expect(screen.getByLabelText('Diffusion prompt')).toHaveValue('Color: ')
 expect(screen.getByLabelText('New tokens')).toHaveValue(11)
})

it('invalidates preflight when held-out data changes and sends validation settings',async()=>{
 mount();await screen.findByRole('option',{name:'Native U-Net'})
 expect(screen.getByRole('tab',{name:'Launch'})).toHaveAttribute('aria-selected','true')
 fireEvent.change(screen.getByLabelText('Diffusion dataset'),{target:{value:'/data/train.jsonl'}})
 fireEvent.click(screen.getByRole('button',{name:'Check settings'}))
 await waitFor(()=>expect(screen.getByRole('button',{name:'Start Training'})).toBeEnabled())
 fireEvent.change(screen.getByLabelText('Diffusion validation dataset'),{target:{value:'/data/validation.jsonl'}})
 expect(screen.getByRole('button',{name:'Start Training'})).toBeDisabled()
 fireEvent.change(screen.getByLabelText('Evaluate every N steps'),{target:{value:'10'}})
 fireEvent.click(screen.getByRole('button',{name:'Check settings'}))
 await waitFor(()=>expect(screen.getByRole('button',{name:'Start Training'})).toBeEnabled())
 fireEvent.click(screen.getByRole('button',{name:'Start Training'}))
 await waitFor(()=>expect(api.startDiffusion).toHaveBeenCalledWith(expect.objectContaining({validation_path:'/data/validation.jsonl',eval_every:10})))
})

it('keeps the image split across objectives and exports the selected consistency run',async()=>{
 vi.mocked(api.diffusionCatalog).mockResolvedValue({models:[...models,
  {...models[0],id:'native_consistency',name:'Consistency Training',family:'native_consistency'}]})
 vi.spyOn(api,'pipelineNotebook').mockRejectedValue(new Error('Export unavailable'))
 mount()
 await screen.findByRole('option',{name:'Consistency Training'})
 fireEvent.change(screen.getByLabelText('Diffusion dataset'),{target:{value:'/data/train.jsonl'}})
 fireEvent.change(screen.getByLabelText('Diffusion model'),{target:{value:'native_consistency'}})
 expect(screen.queryByLabelText('Diffusion noise schedule')).toBeNull()
 fireEvent.click(screen.getByRole('button',{name:'Download .ipynb'}))
 await screen.findByText('Export unavailable')
 expect(api.pipelineNotebook).toHaveBeenCalledWith('diffusion',expect.objectContaining({
  operation:'train',model_id:'native_consistency',dataset_path:'/data/train.jsonl',sampling_steps:1
 }))
 fireEvent.click(screen.getByRole('tab',{name:'Generate'}))
 expect(screen.getByLabelText('Model passes')).toHaveValue(1)
})
