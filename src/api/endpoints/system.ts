import { request } from '../transport'

export const systemApi = {
  health: () => request<{ status: string }>('/system/health'),
  gpuInfo: () => request<{ gpus: import('../types').GpuStats[] }>('/system/gpu'),
  configs: () => request<{ accelerate: string[]; deepspeed: string[] }>('/system/configs'),
}
