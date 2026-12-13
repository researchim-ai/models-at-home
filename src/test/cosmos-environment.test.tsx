import {beforeEach,afterEach,it,expect,vi} from 'vitest'
import {render,screen,fireEvent,waitFor,cleanup,act} from '@testing-library/react'
import {CosmosEnvironment} from '@/components/world/CosmosEnvironment'
import {useDockerStore} from '@/stores/dockerStore'
import i18n from '@/i18n'
const idle={phase:'idle',running:false,root:'/local/runtimes/cosmos',python:null,profile:null,error:null,logs:[]}
const install=vi.fn(),cancel=vi.fn(),onProgress=vi.fn()
beforeEach(async()=>{
 await i18n.changeLanguage('ru');vi.clearAllMocks();useDockerStore.setState({backendMode:'native'})
 install.mockResolvedValue({success:true,python:'/cosmos/python'});cancel.mockResolvedValue({success:true});onProgress.mockReturnValue(()=>{})
 window.electronAPI={cosmosSetup:{status:vi.fn().mockResolvedValue(idle),install,cancel,onProgress}} as never
})
afterEach(()=>{cleanup();delete window.electronAPI;vi.restoreAllMocks();useDockerStore.setState({backendMode:'offline'})})
it('installs the isolated runtime and requests a fresh preflight without restarting the API',async()=>{
 const ready=vi.fn();render(<CosmosEnvironment onReady={ready}/>);await screen.findByText('Окружение ещё не установлено')
 fireEvent.click(screen.getByRole('button',{name:'Установить окружение Cosmos'}))
 await waitFor(()=>expect(install).toHaveBeenCalledOnce());await waitFor(()=>expect(ready).toHaveBeenCalledOnce())
})
it('shows installation progress and cancels through the dedicated channel',async()=>{
 render(<CosmosEnvironment onReady={vi.fn()}/>);await screen.findByText('Окружение ещё не установлено')
 const update=onProgress.mock.calls[0][0]
 act(()=>update({...idle,running:true,phase:'installing-torch',profile:'cuda128',logs:['Downloading torch']}))
 expect(screen.getByText('Установка PyTorch CUDA 12.8')).toBeInTheDocument()
 expect(screen.getByText('Downloading torch')).toBeInTheDocument()
 expect(screen.getByRole('button',{name:'Установка…'})).toBeDisabled()
 fireEvent.click(screen.getByRole('button',{name:'Отменить'}))
 await waitFor(()=>expect(cancel).toHaveBeenCalledOnce())
})
it('shows installation failures and does not claim readiness',async()=>{
 install.mockResolvedValue({success:false,error:'NVIDIA driver unavailable'})
 const ready=vi.fn();render(<CosmosEnvironment onReady={ready}/>);await screen.findByText('Окружение ещё не установлено')
 fireEvent.click(screen.getByRole('button',{name:'Установить окружение Cosmos'}))
 expect(await screen.findByRole('alert')).toHaveTextContent('NVIDIA driver unavailable');expect(ready).not.toHaveBeenCalled()
})
it('does not install a host runtime into a Docker backend',async()=>{
 useDockerStore.setState({backendMode:'docker'});render(<CosmosEnvironment onReady={vi.fn()}/>);await screen.findByText('Окружение ещё не установлено')
 expect(screen.getByRole('button',{name:'Установить окружение Cosmos'})).toBeDisabled();expect(install).not.toHaveBeenCalled()
})
it('explains desktop setup when the preload is unavailable',()=>{
 delete window.electronAPI;render(<CosmosEnvironment onReady={vi.fn()}/>);expect(screen.getByText(/Автоустановка доступна в окне Electron/)).toBeInTheDocument()
})
