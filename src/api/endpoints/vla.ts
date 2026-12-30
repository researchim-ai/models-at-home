import { request } from '../transport'

export interface RobotDemo {
  train:number; validation:number; skipped:number
  config:{dataset_path:string; val_data_path:string; action_type:'continuous'|'discrete'; action_dim:number; state_dim:number; action_horizon:number}
}

export const vlaApi = {
  vlaOnlineDemo: (environment:string, seed:number) =>
    request<RobotDemo['config'] & {domain:string; online_env:string; seed:number}>(
      '/vla/online-demonstrations?' + new URLSearchParams({environment, seed:String(seed)}), {method:'POST'}),
  buildRobotDemo: (data:{source:string; horizon:number; instruction:string; successful_only:boolean}) =>
    request<RobotDemo>('/vla/demonstrations', {method:'POST', body:JSON.stringify(data)}),
  vlaExamples: () => request<{ examples: { domain: string; dataset_path: string; val_data_path: string; synthetic: boolean }[] }>('/vla/examples'),
  vlaRuns: () => request<{ runs: import('../types').TrainingRun[] }>('/vla/runs'),
  preflightVLA: (config: Record<string, unknown>) => request<import('../types').VLAPreflightReport>('/vla/preflight', { method: 'POST', body: JSON.stringify(config) }),
  startVLA: (config: Record<string, unknown>) => request<{ run_id: string }>('/vla/start', { method: 'POST', body: JSON.stringify(config) }),
  stopVLA: (id: string) => request<{ success: boolean }>(`/vla/stop/${encodeURIComponent(id)}`, { method: 'POST' }),
  predictVLA: (payload: Record<string, unknown>) => request<import('../types').VLAPrediction>('/vla/predict', { method: 'POST', body: JSON.stringify(payload) }),
}
