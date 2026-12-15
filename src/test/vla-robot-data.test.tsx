import {fireEvent,render,screen,waitFor} from '@testing-library/react'
import {QueryClient,QueryClientProvider} from '@tanstack/react-query'
import {afterEach,expect,it,vi} from 'vitest'
import {RobotData} from '@/features/vla/RobotData'
import {api} from '@/api/client'

afterEach(()=>vi.restoreAllMocks())

function setup(architecture='native_vla'){
  vi.spyOn(api,'environmentJobs').mockResolvedValue({runs:[]})
  vi.spyOn(api,'environmentConnections').mockResolvedValue({connections:[]})
  vi.spyOn(api,'worldDatasetJobs').mockResolvedValue({jobs:[]})
  vi.spyOn(api,'worldDatasetCatalog').mockResolvedValue({datasets:[]})
  vi.spyOn(api,'previewWorldDataset').mockResolvedValue({frames:[],episode_id:'a',actions:[],states:[],transitions:1,rewards:[],dones:[]})
  vi.spyOn(api,'worldDatasetLibrary').mockResolvedValue({datasets:[{
    name:'PushT',id:'worlddata_test',repo_id:'lerobot/pusht',source:'',revision:'x',license:'MIT',fps:10,episodes:2,frames:128,
    train_episodes:1,validation_episodes:1,config:{action_type:'continuous',action_dim:2,state_dim:2,dataset_path:'a',val_data_path:'b',image_size:64,sequence_length:4,discrete_classes:[]},
  }]})
  const apply=vi.fn()
  render(<QueryClientProvider client={new QueryClient()}><RobotData architecture={architecture} horizon={8} manual={vi.fn()} apply={apply}/></QueryClientProvider>)
  return apply
}

it('requires a new probe after switching tasks',async()=>{
  setup()
  const check=vi.spyOn(api,'probeEnvironment').mockResolvedValue({ready:true,state_dim:13,frame_size:[128,128]})
  const start=screen.getByText('Собрать траектории')
  expect(start).toBeDisabled()
  fireEvent.click(screen.getByText('Проверить среду'))
  await waitFor(()=>expect(start).toBeEnabled())
  expect(check.mock.calls[0][0]).toMatchObject({env_id:'FetchReach-v4',policy:'expert'})
  fireEvent.click(screen.getByText('Push'))
  expect(start).toBeDisabled()
})

it('only applies a prepared dataset after confirmation and invalidates edited chunks',async()=>{
  const apply=setup('act')
  const demo={train:4,validation:2,skipped:0,config:{action_type:'continuous' as const,action_dim:2,state_dim:2,action_horizon:8,dataset_path:'x',val_data_path:'y'}}
  vi.spyOn(api,'buildRobotDemo').mockResolvedValue(demo)
  fireEvent.click(await screen.findByText('Собрать демонстрации'))
  await screen.findByText('Использовать в VLA')
  expect(apply).not.toHaveBeenCalled()
  fireEvent.change(screen.getByLabelText('Инструкция'),{target:{value:'new'}})
  expect(screen.queryByText('Использовать в VLA')).toBeNull()
  fireEvent.click(screen.getByText('Собрать демонстрации'))
  fireEvent.click(await screen.findByText('Использовать в VLA'))
  expect(apply).toHaveBeenCalledWith(demo)
})

it('does not silently drop robot state for OpenVLA',async()=>{
  setup('openvla')
  expect(await screen.findByText('Собрать демонстрации')).toBeDisabled()
  expect(screen.getByRole('alert')).toHaveTextContent('7D')
})
