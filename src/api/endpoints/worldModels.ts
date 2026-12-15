import { request, authHeaders, getBaseUrl } from '../transport'

export const worldModelsApi = {
  worldResources: (payload: Record<string, unknown>) => request<import('../types').WorldResourceReport>('/world-models/resources/estimate', { method: 'POST', body: JSON.stringify(payload) }),
  benchmarkWorldResources: (payload: Record<string, unknown>) => request<import('../types').WorldResourceReport>('/world-models/resources/benchmark', { method: 'POST', body: JSON.stringify(payload) }),
  startWorldPlay: (payload: Record<string, unknown>) => request<import('../types').LocalWorldFrame & { session_id: string }>('/world-models/play/start', { method: 'POST', body: JSON.stringify(payload) }),
  stepWorldPlay: (payload: Record<string, unknown>) => request<import('../types').LocalWorldFrame>('/world-models/play/step', { method: 'POST', body: JSON.stringify(payload) }),
  resetWorldPlay: (payload: Record<string, unknown>) => request<import('../types').LocalWorldFrame>('/world-models/play/reset', { method: 'POST', body: JSON.stringify(payload) }),
  stopWorldPlay: (id: string) => request<{ success: boolean }>('/world-models/play/stop', { method: 'POST', body: JSON.stringify({ session_id: id }) }),
  worldDatasetCatalog: () => request<{datasets:import('../world-dataset-types').WorldDatasetPreset[]}>('/world-models/datasets/catalog'),
  worldDatasetLibrary: () => request<{datasets:import('../world-dataset-types').PreparedWorldDataset[]}>('/world-models/datasets/local'),
  worldDatasetJobs: () => request<{jobs:import('../world-dataset-types').WorldDatasetJob[]}>('/world-models/datasets/jobs'),
  prepareWorldDataset: (data:{dataset_id:string;episodes:number;start_episode:number;max_frames:number;image_size:number;validation_fraction:number;seed:number}) => request<{run_id:string}>('/world-models/datasets/prepare',{method:'POST',body:JSON.stringify(data)}),
  stopWorldDataset: (id:string) => request<{success:boolean}>(`/world-models/datasets/jobs/${encodeURIComponent(id)}/stop`,{method:'POST'}),
  previewWorldDataset: (id:string) => request<import('../world-dataset-types').WorldDatasetPreview>(`/world-models/datasets/${encodeURIComponent(id)}/preview`),
  worldFoundationModels: () => request<{ models: import('../types').WorldFoundationModel[]; domains: Record<string, number>; checked_at: string }>('/world-models/foundation/models'),
  worldFoundationJobs: () => request<{ runs: import('../types').TrainingRun[] }>('/world-models/foundation/jobs'),
  preflightFoundation: (config: Record<string, unknown>) => request<{ ready: boolean; checks: { name: string; status: string; detail: string }[] }>('/world-models/foundation/preflight', { method: 'POST', body: JSON.stringify(config) }),
  generateFoundation: (config: Record<string, unknown>) => request<{ run_id: string }>('/world-models/foundation/generate', { method: 'POST', body: JSON.stringify(config) }),
  downloadFoundation: (config: Record<string, unknown>) => request<{ run_id: string }>('/world-models/foundation/download', { method: 'POST', body: JSON.stringify(config) }),
  stopFoundation: (id: string) => request<{ success: boolean }>(`/world-models/foundation/stop/${encodeURIComponent(id)}`, { method: 'POST' }),
  foundationResult: (id: string) => request<import('../types').WorldFoundationResult>(`/world-models/foundation/jobs/${encodeURIComponent(id)}/result`),
  foundationVideo: async (id: string) => {
    const response = await fetch(`${await getBaseUrl()}/world-models/foundation/jobs/${encodeURIComponent(id)}/video`, { headers: await authHeaders() });
    if (!response.ok) throw new Error('Не удалось загрузить видео');
    return response.blob();
  },
  worldExamples: () => request<{ dataset_path: string; val_data_path: string }>('/world-models/examples'),
  worldRuns: () => request<{ runs: import('../types').TrainingRun[] }>('/world-models/runs'),
  preflightWorld: (config: Record<string, unknown>) => request<{ ready: boolean; checks: { name: string; status: string; detail: string }[] }>('/world-models/preflight', { method: 'POST', body: JSON.stringify(config) }),
  startWorld: (config: Record<string, unknown>) => request<{ run_id: string }>('/world-models/start', { method: 'POST', body: JSON.stringify(config) }),
  stopWorld: (id: string) => request<{ success: boolean }>(`/world-models/stop/${encodeURIComponent(id)}`, { method: 'POST' }),
  rolloutWorld: (payload: Record<string, unknown>) => request<{ planning?: {actions:unknown[]; baseline:number; score:number; candidates:number; discount:number; seed:number; uses_done:boolean} | null; frames: string[]; states: number[][] | null; rewards: number[] | null; done_probabilities: number[] | null; warning: string }>('/world-models/rollout', { method: 'POST', body: JSON.stringify(payload) }),
}
