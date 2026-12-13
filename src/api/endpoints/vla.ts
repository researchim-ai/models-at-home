import { request } from '../transport'

export const vlaApi = {
  vlaExamples: () => request<{ examples: { domain: string; dataset_path: string; val_data_path: string; synthetic: boolean }[] }>('/vla/examples'),
  vlaRuns: () => request<{ runs: import('../types').TrainingRun[] }>('/vla/runs'),
  preflightVLA: (config: Record<string, unknown>) => request<import('../types').VLAPreflightReport>('/vla/preflight', { method: 'POST', body: JSON.stringify(config) }),
  startVLA: (config: Record<string, unknown>) => request<{ run_id: string }>('/vla/start', { method: 'POST', body: JSON.stringify(config) }),
  stopVLA: (id: string) => request<{ success: boolean }>(`/vla/stop/${encodeURIComponent(id)}`, { method: 'POST' }),
  predictVLA: (payload: Record<string, unknown>) => request<import('../types').VLAPrediction>('/vla/predict', { method: 'POST', body: JSON.stringify(payload) }),
}
