import { request } from '../transport'

export interface Diagnostics {
  python:string
  system:string
  packages:Record<string,string|null>
  probe:{ok:boolean; device?:string; cuda?:string; error?:string}
  storage:{free:number; total:number; partial:boolean; groups:Record<string,{bytes:number; files:number}>}
}

export const systemApi = {
  diagnostics: () => request<Diagnostics>('/system/diagnostics', {method:'POST'}),
  health: () => request<{ status: string }>('/system/health'),
  gpuInfo: () => request<{ gpus: import('../types').GpuStats[] }>('/system/gpu'),
  configs: () => request<{ accelerate: string[]; deepspeed: string[] }>('/system/configs'),
}
