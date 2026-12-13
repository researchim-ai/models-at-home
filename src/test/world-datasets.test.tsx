import {beforeEach,afterEach,it,expect,vi} from 'vitest'
import {render,screen,fireEvent,waitFor,cleanup} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {api} from '@/api/client'
import {WorldDatasets} from '@/components/world/WorldDatasets'
import i18n from '@/i18n'
const preset={id:'pusht',name:'PushT',repo_id:'lerobot/pusht',revision:'a'.repeat(40),description:'Динамика толкания',episodes:206,fps:10,camera:'observation.image',resolution:[96,96],action_dim:2,state_dim:2,license:'MIT',domain:'2D',source:'https://huggingface.co/datasets/lerobot/pusht',format:'LeRobot v2.1'}
const config={dataset_path:'/data/train.jsonl',val_data_path:'/data/validation.jsonl',action_type:'continuous',action_dim:2,state_dim:2,discrete_classes:[],image_size:64,sequence_length:4}
const prepared={id:'worlddata_one',name:'PushT',source:preset.source,repo_id:preset.repo_id,revision:preset.revision,license:'MIT',fps:10,episodes:5,frames:640,train_episodes:4,validation_episodes:1,config}
let clients:QueryClient[]=[]
beforeEach(async()=>{await i18n.changeLanguage('ru');vi.spyOn(api,'worldDatasetCatalog').mockResolvedValue({datasets:[preset]});vi.spyOn(api,'worldDatasetLibrary').mockResolvedValue({datasets:[]});vi.spyOn(api,'worldDatasetJobs').mockResolvedValue({jobs:[]})})
afterEach(()=>{cleanup();clients.forEach(c=>c.clear());clients=[];vi.restoreAllMocks()})
function show(onUse=vi.fn()) {const client=new QueryClient({defaultOptions:{queries:{retry:false}}});clients.push(client);return {...render(<QueryClientProvider client={client}><WorldDatasets onUse={onUse} onDemo={vi.fn()} demoReady/></QueryClientProvider>),onUse}}
it('downloads the requested subset, shows completion and passes exact training settings',async()=>{
 let complete=false
 vi.mocked(api.worldDatasetJobs).mockImplementation(async()=>({jobs:complete?[{run_id:'job1',dataset_id:'pusht',status:'completed',process_running:false,completed_episodes:5,total_episodes:5,dataset:prepared}]:[]}))
 vi.mocked(api.worldDatasetLibrary).mockImplementation(async()=>({datasets:complete?[prepared]:[]}))
 const download=vi.spyOn(api,'prepareWorldDataset').mockImplementation(async()=>{complete=true;return {run_id:'job1'}})
 const {onUse}=show()
 const button=await screen.findByRole('button',{name:'Скачать и подготовить'});await waitFor(()=>expect(button).toBeEnabled());fireEvent.click(button)
 await waitFor(()=>expect(download).toHaveBeenCalledWith({dataset_id:'pusht',episodes:5,start_episode:0,max_frames:128,image_size:64,validation_fraction:.2,seed:42}))
 expect(await screen.findByText('Датасет готов')).toBeInTheDocument()
 await screen.findByText('/data/train.jsonl')
 fireEvent.click(screen.getAllByRole('button',{name:'Использовать для обучения'})[0])
 expect(onUse).toHaveBeenCalledWith(config)
})
it('previews frames and aligned actions from the local dataset',async()=>{
 vi.mocked(api.worldDatasetLibrary).mockResolvedValue({datasets:[prepared]})
 vi.spyOn(api,'previewWorldDataset').mockResolvedValue({episode_id:'episode-1',frames:['data:image/png;base64,a','data:image/png;base64,b'],actions:[[1,2]],states:[[0,0],[1,2]],transitions:127,rewards:[],dones:[]})
 show();fireEvent.click(await screen.findByRole('button',{name:'Предпросмотр'}))
 expect(await screen.findByRole('img',{name:'Кадр 0'})).toHaveAttribute('src','data:image/png;base64,a')
 expect(screen.getByText('a=[1,2]')).toBeInTheDocument()
 expect(api.previewWorldDataset).toHaveBeenCalledWith('worlddata_one')
})
it('blocks invalid episode ranges and surfaces preparation errors for retry',async()=>{
 const download=vi.spyOn(api,'prepareWorldDataset').mockRejectedValue(new Error('HF access denied'))
 show();await screen.findByRole('button',{name:/PushT.*2D/})
 fireEvent.change(screen.getByLabelText('Первый эпизод'),{target:{value:'205'}})
 expect(screen.getByRole('button',{name:'Скачать и подготовить'})).toBeDisabled()
 fireEvent.change(screen.getByLabelText('Первый эпизод'),{target:{value:'0'}})
 fireEvent.click(screen.getByRole('button',{name:'Скачать и подготовить'}))
 expect(await screen.findByRole('alert')).toHaveTextContent('HF access denied')
 expect(screen.getByRole('button',{name:'Скачать и подготовить'})).toBeEnabled()
 expect(download).toHaveBeenCalledTimes(1)
})
it('reattaches to an active preparation and stops its managed worker',async()=>{
 vi.mocked(api.worldDatasetJobs).mockResolvedValue({jobs:[{run_id:'active1',dataset_id:'pusht',status:'downloading',process_running:true,total_episodes:5,current_file:'episode_000000.mp4'}]})
 const stop=vi.spyOn(api,'stopWorldDataset').mockResolvedValue({success:true})
 show();expect(await screen.findByText('episode_000000.mp4')).toBeInTheDocument()
 expect(screen.getByRole('button',{name:'Скачать и подготовить'})).toBeDisabled()
 fireEvent.click(screen.getByRole('button',{name:'Остановить подготовку'}))
 await waitFor(()=>expect(stop).toHaveBeenCalledWith('active1'))
})
