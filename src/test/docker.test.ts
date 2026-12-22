import { beforeEach, expect, it, vi } from 'vitest'

const driver = vi.hoisted(() => ({ listContainers: vi.fn(), listImages: vi.fn(), getContainer: vi.fn(), stop: vi.fn(), remove: vi.fn(), changes: vi.fn() }))
vi.mock('dockerode', () => ({ default: class {
  listContainers = driver.listContainers
  listImages = driver.listImages
  getContainer = driver.getContainer
} }))
import { DockerManager } from '../../electron/docker'

beforeEach(() => {
  vi.clearAllMocks()
  driver.getContainer.mockReturnValue({ stop: driver.stop, remove: driver.remove, changes: driver.changes })
})

it('does not delete a container with a similar name', async () => {
  driver.listContainers.mockResolvedValue([
    { Id: 'other', Names: ['/old-mah-studio-backend'], State: 'running', Labels: {} },
    { Id: 'owned', Names: ['/mah-studio-backend'], State: 'running', Labels: { 'com.modelsathome.studio': '1' } },
  ])
  await new DockerManager('/tmp/runtime').ensureContainerRemoved()
  expect(driver.getContainer).toHaveBeenCalledExactlyOnceWith('owned')
  expect(driver.remove).toHaveBeenCalledOnce()
})

it('refuses to replace an unmanaged container even with the exact name', async () => {
  driver.listContainers.mockResolvedValue([{ Id: 'unmanaged', Names: ['/mah-studio-backend'], State: 'running', Labels: {} }])
  await expect(new DockerManager('/tmp/runtime').ensureContainerRemoved()).rejects.toThrow('unmanaged container')
  expect(driver.stop).not.toHaveBeenCalled()
  expect(driver.remove).not.toHaveBeenCalled()
})


it('does not treat the legacy Streamlit image as a ready Electron API backend', async () => {
  driver.listImages.mockResolvedValue([{ Labels: {} }])
  expect(await new DockerManager('/tmp/runtime').imageExists()).toBe(false)
  driver.listImages.mockResolvedValue([{ Labels: { 'com.modelsathome.studio.backend-schema': '2' } }])
  expect(await new DockerManager('/tmp/runtime').imageExists()).toBe(false)
  driver.listImages.mockResolvedValue([{ Labels: { 'com.modelsathome.studio.backend-schema': '3' } }])
  expect(await new DockerManager('/tmp/runtime').imageExists()).toBe(true)
})

it('preserves legacy container results that have no persistent mount', async () => {
  driver.listContainers.mockResolvedValue([{Id:'old',Names:['/mah-studio-backend'],State:'exited',Labels:{'com.modelsathome.studio':'1'}}])
  driver.changes.mockResolvedValueOnce([{Kind:1,Path:'/app/.jepa/run/encoder.safetensors'}])
  await expect(new DockerManager('/tmp/runtime').ensureContainerRemoved()).rejects.toThrow('/app/.jepa')
  expect(driver.remove).not.toHaveBeenCalled()
})
