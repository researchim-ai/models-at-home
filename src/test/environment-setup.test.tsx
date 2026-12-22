import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BackendBoot } from '@/components/BackendBoot'
import i18n from '@/i18n'
import { EnvironmentSetup } from '@/components/EnvironmentSetup'
import { useDockerStore } from '@/stores/dockerStore'

const status={phase:'idle',running:false,root:'/studio/runtimes',python:null,profile:null,error:null,logs:[]}
const install=vi.fn(), build=vi.fn(), start=vi.fn(), set=vi.fn()
beforeEach(async()=>{
  vi.clearAllMocks();await i18n.changeLanguage('en')
  install.mockResolvedValue({success:true,python:'/studio/python'})
  build.mockResolvedValue({success:true});start.mockResolvedValue({success:true});set.mockResolvedValue({})
  window.electronAPI={setup:{status:vi.fn().mockResolvedValue(status),install,cancel:vi.fn(),onProgress:vi.fn().mockReturnValue(()=>{})},docker:{available:vi.fn().mockResolvedValue(true),imageExists:vi.fn().mockResolvedValue(false),onBuildProgress:vi.fn().mockReturnValue(()=>{}),build,start},config:{set}} as never
  vi.spyOn(useDockerStore.getState(),'loadConfig').mockResolvedValue()
  vi.spyOn(useDockerStore.getState(),'checkBackend').mockResolvedValue()
})
afterEach(()=>{delete window.electronAPI;vi.restoreAllMocks()})
it('installs the selected profile via desktop IPC without requiring a working backend',async()=>{
  render(<EnvironmentSetup/>);await screen.findByText('Ready to install')
  fireEvent.change(screen.getByLabelText('PyTorch profile'),{target:{value:'cuda128'}})
  fireEvent.click(screen.getByRole('button',{name:'Install / repair and start'}))
  await waitFor(()=>expect(install).toHaveBeenCalledWith('cuda128'))
})
it('builds a missing Docker image before starting the container and uses the selected GPU flag',async()=>{
  render(<EnvironmentSetup/>);await screen.findByText('Docker available')
  fireEvent.click(screen.getByRole('button',{name:'Prepare and start Docker'}))
  await waitFor(()=>expect(start).toHaveBeenCalledOnce())
  expect(set).toHaveBeenCalledWith({dockerGpu:false})
  expect(build.mock.invocationCallOrder[0]).toBeLessThan(start.mock.invocationCallOrder[0])
})
it('shows install failure and allows retry',async()=>{
  install.mockResolvedValue({success:false,error:'Offline: download failed'})
  render(<EnvironmentSetup/>);await screen.findByText('Ready to install')
  fireEvent.click(screen.getByRole('button',{name:'Install / repair and start'}))
  expect(await screen.findByRole('alert')).toHaveTextContent('Offline: download failed')
  expect(screen.getByRole('button',{name:'Install / repair and start'})).toBeEnabled()
})

it.each([
  ['en', 'Set up Models at Home'],
  ['ru', 'Первый запуск студии'],
])('offers setup on an empty Windows machine in %s without starting a download', async (language, heading) => {
  await i18n.changeLanguage(language)
  const store = useDockerStore.getState()
  vi.spyOn(store, 'subscribeToBootPhase').mockReturnValue(() => {})
  Object.assign(window.electronAPI!, {app: {platform: async () => 'win32'}})
  useDockerStore.setState({bootPhase: {phase:'setup-required'}, backendOnline:false})
  const client = new QueryClient()
  const page = render(<QueryClientProvider client={client}><BackendBoot>workspace</BackendBoot></QueryClientProvider>)
  try {
    expect(await screen.findByRole('heading', {name:heading})).toBeInTheDocument()
    expect(await screen.findByRole('option', {name:'CPU'})).toBeInTheDocument()
    expect(screen.getByRole('option', {name:/NVIDIA CUDA/})).toBeInTheDocument()
    expect(screen.queryByText(/Apple Silicon|ENOENT|Не удалось запустить/)).toBeNull()
    expect(install).not.toHaveBeenCalled()
  } finally {
    page.unmount()
    client.clear()
    useDockerStore.setState({bootPhase:store.bootPhase, backendOnline:store.backendOnline})
  }
})
